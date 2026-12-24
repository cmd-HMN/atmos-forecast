from __future__ import annotations

import importlib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl

from common.config import ASSETS_DIR, PROJECT_ROOT, load_yaml_config
from common.eta import ETATracker
from common.exceptions import DataMissingError, PipelineError
from common.jinja import ReadmeGenerator
from common.logging import log_exception, setup_logging


def _register_builtin_families() -> None:
    importlib.import_module("model.baseline")
    importlib.import_module("model.statistical")
    importlib.import_module("model.deep")


class ModelRunner:
    def __init__(
        self,
        config_path: Path | None = None,
        assets_dir: Path | None = None,
        readme_path: Path | None = None,
        skip_plots: bool = False,
        write_readme: bool = True,
        use_rich: bool = True,
    ) -> None:
        self.logger = setup_logging("model", use_rich=use_rich)
        self.root = PROJECT_ROOT
        self.cfg = load_yaml_config(config_path)
        self.assets_dir = assets_dir or (ASSETS_DIR / "model")
        self.readme_path = readme_path or (self.root / "model" / "README.md")
        self.skip_plots = skip_plots
        self.write_readme = write_readme
        self.use_rich = use_rich
        self.generator = ReadmeGenerator(self.root / "model" / "templates")

    def _resolve_target_keys(
        self, family: str, model_keys: list[str] | None
    ) -> list[str]:
        from model.registry import ModelRegistry

        _register_builtin_families()
        if model_keys:
            for key in model_keys:
                ModelRegistry.get(key)
            return list(model_keys)
        return ModelRegistry.list_keys(family=family)

    def _run_single_model(
        self,
        key: str,
        splits_cache: dict[str, dict[str, pl.DataFrame]],
        feature_cols: list[str],
        models_dir: Path,
        eval_only: bool,
    ) -> dict[str, Any]:
        from model.registry import ModelRegistry

        inst = ModelRegistry.create(key)
        splits = splits_cache[inst.dataset_variant]
        raw_splits = splits_cache.get("tab_raw")
        out_path = inst.artifact_path(models_dir)

        if eval_only:
            if not out_path.is_file():
                raise DataMissingError(
                    f"Missing saved model for --eval-only: {out_path}"
                )
            bundle = inst.load_bundle(out_path)
            inst.models = bundle["models"]
            inst.feature_cols = list(bundle["feature_cols"])
            inst.rain_threshold = bundle.get("rain_threshold")
            inst.clip_bounds = bool(bundle.get("clip_bounds", True))
            inst.cv_summary = list(bundle.get("cv_summary", []))
            for extra_attr in ("delta_targets", "target_regressors", "top_k"):
                if extra_attr in bundle and hasattr(inst, extra_attr):
                    setattr(inst, extra_attr, bundle[extra_attr])
            metrics = inst.evaluate(
                splits, inst.feature_cols, self.cfg, raw_splits=raw_splits
            )
            saved_path = out_path
        else:
            inst.fit(splits["train"], splits["val"], feature_cols, self.cfg)
            metrics = inst.evaluate(
                splits, feature_cols, self.cfg, raw_splits=raw_splits
            )
            saved_path = inst.save(models_dir)

        sanity = inst.run_sanity_tests(
            splits["test"],
            feature_cols,
            self.cfg,
            saved_path=saved_path,
            raw_test_df=raw_splits["test"] if raw_splits is not None else None,
        )
        return {
            "registry_key": inst.registry_key(),
            "family": inst.family,
            "dataset_variant": inst.dataset_variant,
            "description": inst.description,
            "artifact_path": str(saved_path.relative_to(self.root)),
            "size_kb": round(saved_path.stat().st_size / 1024.0, 1),
            "metrics": metrics,
            "rain_clf_metrics": inst.rain_clf_metrics,
            "sanity": sanity,
        }

    def run(
        self,
        family: str = "baseline",
        model_keys: list[str] | None = None,
        eval_only: bool = False,
        push: bool = False,
        download_data: bool = False,
    ) -> dict[str, Any]:
        keys = self._resolve_target_keys(family=family, model_keys=model_keys)
        n_plots = 0 if self.skip_plots else 2
        total = (
            1
            + len(keys)
            + 1
            + n_plots
            + (1 if push else 0)
            + (1 if self.write_readme else 0)
        )
        eta = ETATracker(total_steps=max(total, 1), use_rich=self.use_rich)
        try:
            with eta:
                with eta.step("Loading processed splits & persistence baseline..."):
                    from model.core.data import (
                        load_persistence_baseline,
                        load_splits,
                        resolve_models_dir,
                        resolve_processed_dir,
                    )
                    from model.core.metrics import compare_against_baseline
                    from model.registry import ChampionSelector, ModelRegistry

                    proc_dir = resolve_processed_dir(
                        self.cfg, root=self.root, download=download_data
                    )
                    models_dir = resolve_models_dir(self.cfg, root=self.root)
                    baseline_metrics = load_persistence_baseline(proc_dir)

                    needed_variants = {"tab_raw"}
                    for k in keys:
                        needed_variants.add(ModelRegistry.get(k).dataset_variant)
                    splits_cache: dict[str, dict[str, pl.DataFrame]] = {}
                    feature_cols: list[str] = []
                    for var in sorted(needed_variants):
                        sp, fcols, _ = load_splits(var, self.cfg, root=self.root)
                        splits_cache[var] = sp
                        feature_cols = fcols

                candidates: list[dict[str, Any]] = []
                action = "Evaluating" if eval_only else "Training & evaluating"
                for key in keys:
                    with eta.step(f"{action} {key}..."):
                        candidates.append(
                            self._run_single_model(
                                key,
                                splits_cache,
                                feature_cols,
                                models_dir,
                                eval_only=eval_only,
                            )
                        )

                with eta.step("Selecting champion & writing leaderboard..."):
                    selector = ChampionSelector(baseline_metrics)
                    leaderboard_df, champion = selector.build_leaderboard(candidates)
                    target_family = family if family != "all" else champion["family"]
                    lb_path, ch_path = selector.save_reports(
                        models_dir / target_family,
                        leaderboard_df,
                        champion,
                        promote_only_if_better=not eval_only,
                    )
                    promoted = selector.last_promoted
                    champ_cand = next(
                        c
                        for c in candidates
                        if c["registry_key"] == champion["registry_key"]
                    )
                    comparison_df = compare_against_baseline(
                        champ_cand["metrics"], baseline_metrics
                    )

                plots: dict[str, str] = {}
                if not self.skip_plots:
                    from model.plots.charts import (
                        plot_champion_vs_persistence,
                        plot_leaderboard_rmse,
                    )

                    with eta.step("Plot: Test RMSE leaderboard"):
                        p1 = plot_leaderboard_rmse(
                            leaderboard_df,
                            self.assets_dir / "baseline_leaderboard_rmse.png",
                        )
                        plots["leaderboard_rmse"] = str(p1.relative_to(self.root))
                    with eta.step("Plot: Champion vs persistence"):
                        p2 = plot_champion_vs_persistence(
                            comparison_df,
                            champion["registry_key"],
                            self.assets_dir / "champion_vs_persistence.png",
                        )
                        plots["champion_vs_persistence"] = str(
                            p2.relative_to(self.root)
                        )
                    for key_name, fname in (
                        ("shap_global", "shap_global_importance.png"),
                        ("shap_local", "shap_local_latest.png"),
                        ("shap_beeswarm", "shap_beeswarm_aqi.png"),
                        ("lime_local", "lime_local_latest.png"),
                        ("shap_lime_agree", "shap_vs_lime_agreement.png"),
                        ("stat_leaderboard", "statistical_leaderboard_rmse.png"),
                        ("stat_traces", "statistical_forecast_traces.png"),
                        ("prophet_comp", "prophet_components_aqi.png"),
                        ("deep_leaderboard", "deep_leaderboard_rmse.png"),
                        ("deep_traces", "deep_forecast_traces.png"),
                    ):
                        candidate_plot = self.assets_dir / fname
                        if candidate_plot.is_file():
                            plots[key_name] = str(candidate_plot.relative_to(self.root))

                pushed_count = 0
                if push and promoted:
                    with eta.step("Pushing model artifacts to Hopsworks..."):
                        from data.storage.hopsworks import push_dataset

                        remote_root = str(
                            self.cfg.get("models", {}).get(
                                "remote_root", "Resources/models"
                            )
                        )
                        subdirs = None if family == "all" else [family]
                        pushed_count = len(
                            push_dataset(
                                subdirs=subdirs,
                                local_dir=models_dir,
                                remote_root=remote_root,
                                use_rich=self.use_rich,
                            )
                        )
                elif push and not promoted:
                    self.logger.info(
                        "Skipping Hopsworks model push: challenger did not beat existing champion on validation."
                    )

                if self.write_readme:
                    with eta.step("Rendering model/README.md via Jinja2..."):
                        self._write_readme(
                            leaderboard_df=leaderboard_df,
                            champion=champion,
                            comparison_df=comparison_df,
                            candidates=candidates,
                            plots=plots,
                        )

            status_msg = "promoted" if promoted else "kept_existing"
            self.logger.info(
                f"Model pipeline completed in {eta.format_duration(eta.elapsed_seconds())} | champion={champion['registry_key']} (+{champion['mean_rmse_gain_pct']}% Test, +{champion['val_rmse_gain_pct']}% Val, status={status_msg})"
            )
            return {
                "champion": champion,
                "promoted": promoted,
                "leaderboard": leaderboard_df,
                "comparison": comparison_df,
                "leaderboard_path": lb_path,
                "champion_path": ch_path,
                "plots": plots,
                "pushed_count": pushed_count,
            }
        except Exception as exc:
            log_exception(self.logger, exc, context="Model pipeline failed")
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f"Model pipeline failed: {exc}") from exc

    def _write_readme(
        self,
        leaderboard_df: pl.DataFrame,
        champion: dict[str, Any],
        comparison_df: pl.DataFrame,
        candidates: list[dict[str, Any]],
        plots: dict[str, str],
    ) -> None:
        from model.core.data import KPI_TARGETS

        test_comp = comparison_df.filter(pl.col("split") == "test")
        champ_test_rows: list[dict[str, Any]] = []
        for tgt in KPI_TARGETS:
            sub = test_comp.filter(pl.col("target") == tgt)
            if sub.is_empty():
                continue
            by_m = {str(r["metric"]): r for r in sub.iter_rows(named=True)}
            champ_test_rows.append(
                {
                    "target": tgt,
                    "base_rmse": by_m["rmse"]["baseline"],
                    "mod_rmse": by_m["rmse"]["model"],
                    "rmse_pct": by_m["rmse"]["pct_change"],
                    "base_mae": by_m["mae"]["baseline"],
                    "mod_mae": by_m["mae"]["model"],
                    "base_r2": by_m["r2"]["baseline"],
                    "mod_r2": by_m["r2"]["model"],
                    "improved": by_m["rmse"]["improved"],
                }
            )
        artifacts = [
            {
                "path": c["artifact_path"],
                "family": c["family"],
                "size_kb": c["size_kb"],
                "description": c["description"],
            }
            for c in candidates
        ]
        per_target_matrix: list[dict[str, Any]] = []
        lb_dicts = leaderboard_df.to_dicts()
        model_names = [str(r["model"]) for r in lb_dicts]
        for tgt in KPI_TARGETS:
            col = f"{tgt}_rmse"
            vals = [float(r[col]) for r in lb_dicts if col in r]
            best_val = min(vals) if vals else 0.0
            cells = [
                {
                    "val": f"{float(r[col]):.3f}",
                    "is_best": abs(float(r[col]) - best_val) < 1e-9,
                }
                for r in lb_dicts
                if col in r
            ]
            per_target_matrix.append({"target": tgt, "cells": cells})

        context: dict[str, Any] = {
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC"),
            "registered_count": len(candidates),
            "champion": champion,
            "champion_badge": champion["registry_key"].replace("_", "__"),
            "leaderboard_rows": lb_dicts,
            "model_names": model_names,
            "per_target_matrix": per_target_matrix,
            "champion_test_rows": champ_test_rows,
            "artifacts": artifacts,
            "plots": plots,
        }
        self.generator.render("README.md.j2", context, self.readme_path)
        self.logger.info(f"Generated {self.readme_path}")


def run_models(
    family: str = "baseline",
    model_keys: list[str] | None = None,
    config_path: Path | None = None,
    eval_only: bool = False,
    push: bool = False,
    download_data: bool = False,
    skip_plots: bool = False,
    write_readme: bool = True,
    use_rich: bool = True,
) -> dict[str, Any]:
    runner = ModelRunner(
        config_path=config_path,
        skip_plots=skip_plots,
        write_readme=write_readme,
        use_rich=use_rich,
    )
    return runner.run(
        family=family,
        model_keys=model_keys,
        eval_only=eval_only,
        push=push,
        download_data=download_data,
    )
