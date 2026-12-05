import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.config import ASSETS_DIR, PROJECT_ROOT, load_yaml_config
from common.eta import ETATracker
from common.exceptions import PipelineError
from common.jinja import ReadmeGenerator
from common.logging import log_exception, setup_logging
from data.storage.hopsworks import push_dataset
from preprocessing.plots.charts import (
    plot_p1_overview,
    plot_p2_wind_vectors,
    plot_p3_t_vs_target,
    plot_p4_baseline_rmse,
    plot_p4_splits,
)
from preprocessing.stages.features_base import run_p2
from preprocessing.stages.features_lag import TARGET_COLS, run_p3
from preprocessing.stages.ingest import run_p1
from preprocessing.stages.splits import run_p4


class PreprocessRunner:
    def __init__(
        self,
        config_path: Path | None = None,
        assets_dir: Path | None = None,
        readme_path: Path | None = None,
        skip_plots: bool = False,
        write_readme: bool = True,
    ) -> None:
        self.logger = setup_logging("preprocess")
        self.root = PROJECT_ROOT
        self.cfg = load_yaml_config(config_path)
        self.assets_dir = assets_dir or (ASSETS_DIR / "preprocess")
        self.readme_path = readme_path or (self.root / "preprocessing" / "README.md")
        self.skip_plots = skip_plots
        self.write_readme = write_readme
        self.generator = ReadmeGenerator(self.root / "preprocessing" / "templates")

    def run(
        self,
        stage: str = "all",
        log_cols: list[str] | None = None,
        fetch_live: bool = False,
        push: bool = False,
        push_all: bool = False,
    ) -> dict[str, Any]:
        stages = ["p1", "p2", "p3", "p4"] if stage == "all" else [stage]
        total = len(stages) + (0 if self.skip_plots else 1) + (1 if push else 0) + (1 if self.write_readme and stage == "all" else 0)
        eta = ETATracker(total_steps=max(total, 1))
        results: dict[str, Any] = {}
        try:
            if "p1" in stages:
                with eta.step("Stage P1: ingest, parity, bounds, causal ffill..."):
                    results["p1"] = run_p1(self.root, self.cfg, fetch_live_flag=fetch_live)
            if "p2" in stages:
                with eta.step("Stage P2: wind vectors, log1p, cyclical & wind anomaly..."):
                    results["p2"] = run_p2(self.root, self.cfg, log_cols=log_cols)
            if "p3" in stages:
                with eta.step("Stage P3: causal lags, targets, leakage & live checks..."):
                    results["p3"] = run_p3(self.root, self.cfg, log_cols=log_cols)
            if "p4" in stages:
                with eta.step("Stage P4: 48h-gap splits, scalers, exports & checks..."):
                    results["p4"] = run_p4(self.root, self.cfg, log_cols=log_cols)

            plots: dict[str, str] = {}
            if not self.skip_plots:
                with eta.step("Generating preprocessing plots into assets/preprocess/..."):
                    plots = self._render_plots(results)

            pushed_count = 0
            if push:
                with eta.step("Pushing dataset to Hopsworks..."):
                    subdirs = None if push_all else ["raw", "live"]
                    pushed = push_dataset(subdirs=subdirs)
                    pushed_count = len(pushed)

            if self.write_readme and stage == "all":
                with eta.step("Rendering preprocessing/README.md via Jinja2..."):
                    proc_dir = self.root / self.cfg["paths"]["processed_dir"]
                    parity = json.loads((proc_dir / "parity_report.json").read_text(encoding="utf-8"))
                    context = {
                        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                        "stage": stage,
                        "feature_count": len(results["p4"]["feature_cols"]),
                        "target_count": len(TARGET_COLS),
                        "readiness": results["p3"]["readiness"],
                        "pushed_count": pushed_count,
                        "parity": parity,
                        "splits_meta": results["p4"]["splits_meta"],
                        "baseline": results["p4"]["baseline"],
                        "plots": plots,
                    }
                    self.generator.render("README.md.j2", context, self.readme_path)
                    self.logger.info(f"Generated {self.readme_path}")

            self.logger.info(f"Preprocessing ({stage}) completed in {eta.format_duration(eta.elapsed_seconds())}")
            results["plots"] = plots
            results["pushed_count"] = pushed_count
            return results
        except Exception as exc:
            log_exception(self.logger, exc, context=f"Preprocessing stage '{stage}' failed")
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f"Preprocessing stage '{stage}' failed: {exc}") from exc

    def _render_plots(self, results: dict[str, Any]) -> dict[str, str]:
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        saved: dict[str, Path] = {}
        if "p1" in results:
            saved["p1_overview"] = plot_p1_overview(
                results["p1"]["clean"],
                results["p1"]["archive_end"],
                results["p1"]["snapped_times"],
                self.assets_dir / "p1_overview.png",
            )
        if "p2" in results:
            saved["p2_wind"] = plot_p2_wind_vectors(results["p2"], self.assets_dir / "p2_wind_vectors.png")
        if "p3" in results:
            saved["p3_targets"] = plot_p3_t_vs_target(results["p3"]["tabular"], self.assets_dir / "p3_t_vs_target.png")
        if "p4" in results:
            saved["p4_splits"] = plot_p4_splits(results["p4"]["raw_splits"], self.assets_dir / "p4_splits.png")
            saved["p4_baseline"] = plot_p4_baseline_rmse(results["p4"]["baseline"], self.assets_dir / "p4_baseline_rmse.png")
        return {k: str(p.relative_to(self.root)) for k, p in saved.items()}


def run_preprocessing(
    stage: str = "all",
    config_path: Path | None = None,
    log_cols: list[str] | None = None,
    fetch_live: bool = False,
    skip_plots: bool = False,
    write_readme: bool = True,
    push: bool = False,
    push_all: bool = False,
) -> dict[str, Any]:
    runner = PreprocessRunner(
        config_path=config_path,
        skip_plots=skip_plots,
        write_readme=write_readme,
    )
    return runner.run(
        stage=stage,
        log_cols=log_cols,
        fetch_live=fetch_live,
        push=push,
        push_all=push_all,
    )
