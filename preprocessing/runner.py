import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from common.config import ASSETS_DIR, PROJECT_ROOT, load_yaml_config
from common.eta import ETATracker
from common.exceptions import PipelineError
from common.jinja import ReadmeGenerator
from common.logging import log_exception, setup_logging


class PreprocessRunner:
    def __init__(
        self,
        config_path: Path | None = None,
        assets_dir: Path | None = None,
        readme_path: Path | None = None,
        skip_plots: bool = False,
        write_readme: bool = True,
        use_rich: bool = True,
    ) -> None:
        self.logger = setup_logging("preprocess", use_rich=use_rich)
        self.root = PROJECT_ROOT
        self.cfg = load_yaml_config(config_path)
        self.assets_dir = assets_dir or (ASSETS_DIR / "preprocess")
        self.readme_path = readme_path or (self.root / "preprocessing" / "README.md")
        self.skip_plots = skip_plots
        self.write_readme = write_readme
        self.use_rich = use_rich
        self.generator = ReadmeGenerator(self.root / "preprocessing" / "templates")

    def run(
        self,
        stage: str = "all",
        log_cols: list[str] | None = None,
        skew_method: str | None = None,
        fetch_live: bool = False,
        push: bool = False,
        push_all: bool = False,
    ) -> dict[str, Any]:
        stages = ["p1", "p2", "p3", "p4"] if stage == "all" else [stage]
        active_skew = skew_method or str(
            self.cfg["features"].get("skew_method", "log1p")
        )
        p2_plot_count = 3 if active_skew == "both" else 2
        plot_counts = {"p1": 2, "p2": p2_plot_count, "p3": 3, "p4": 4}
        n_plots = 0 if self.skip_plots else sum(plot_counts[s] for s in stages)
        total = (
            len(stages)
            + n_plots
            + (1 if push else 0)
            + (1 if self.write_readme and stage == "all" else 0)
        )
        eta = ETATracker(total_steps=max(total, 1), use_rich=self.use_rich)
        results: dict[str, Any] = {}
        try:
            with eta:
                if "p1" in stages:
                    with eta.step(
                        "Ingest, UTC :15 snap, parity, bounds, causal ffill..."
                    ):
                        from preprocessing.stages.ingest import run_p1

                        results["p1"] = run_p1(
                            self.root, self.cfg, fetch_live_flag=fetch_live
                        )
                if "p2" in stages:
                    with eta.step(
                        "Domain transforms: wind vectors, log1p/YJ, cyclical & anomaly..."
                    ):
                        from preprocessing.stages.features_base import run_p2

                        results["p2"] = run_p2(
                            self.root,
                            self.cfg,
                            log_cols=log_cols,
                            skew_method=skew_method,
                        )
                if "p3" in stages:
                    with eta.step(
                        "Causal lags, t+24 targets, leakage & live readiness..."
                    ):
                        from preprocessing.stages.features_lag import run_p3

                        results["p3"] = run_p3(
                            self.root,
                            self.cfg,
                            log_cols=log_cols,
                            skew_method=skew_method,
                        )
                if "p4" in stages:
                    with eta.step(
                        "Chronological 48h-gap splits, scalers, exports & checks..."
                    ):
                        from preprocessing.stages.splits import run_p4

                        results["p4"] = run_p4(
                            self.root,
                            self.cfg,
                            log_cols=log_cols,
                            skew_method=skew_method,
                        )

                plots: dict[str, str] = {}
                if not self.skip_plots:
                    plots = self._render_plots(results, eta)

                pushed_count = 0
                if push:
                    with eta.step("Pushing dataset to Hopsworks..."):
                        from data.storage.hopsworks import push_dataset

                        subdirs = None if push_all else ["raw", "live"]
                        pushed_count = len(push_dataset(subdirs=subdirs))

                if self.write_readme and stage == "all":
                    with eta.step("Rendering preprocessing/README.md via Jinja2..."):
                        from preprocessing.stages.features_lag import TARGET_COLS

                        proc_dir = self.root / self.cfg["paths"]["processed_dir"]
                        parity = json.loads(
                            (proc_dir / "parity_report.json").read_text(
                                encoding="utf-8"
                            )
                        )
                        manifest = json.loads(
                            (proc_dir / "manifest.json").read_text(encoding="utf-8")
                        )
                        tr_df = results["p4"]["raw_splits"]["train"]
                        te_df = results["p4"]["raw_splits"]["test"]
                        ws_tr, ws_te = (
                            float(tr_df["wind_speed"].median()),
                            float(te_df["wind_speed"].median()),
                        )
                        aqi_tr, aqi_te = (
                            float(tr_df["aqi"].median()),
                            float(te_df["aqi"].median()),
                        )
                        clean_df = results["p1"]["clean"]
                        base_df = results["p2"]
                        feat_cols = results["p4"]["feature_cols"]
                        feature_groups = [
                            {
                                "group": "Raw cleaned sensors",
                                "count": len(
                                    [c for c in feat_cols if c in clean_df.columns]
                                ),
                                "examples": "aqi, pm25, temp, humidity, pressure, wind_speed, rain_mm",
                            },
                            {
                                "group": "log1p skew transforms",
                                "count": len(
                                    [c for c in feat_cols if c.endswith("_log")]
                                ),
                                "examples": "pm25_log, pm10_log, co_log, dust_log, wind_speed_log, rain_mm_log",
                            },
                            {
                                "group": "Yeo-Johnson skew transforms",
                                "count": len(
                                    [c for c in feat_cols if c.endswith("_yj")]
                                ),
                                "examples": "pm25_yj, pm10_yj, co_yj, dust_yj, aod_yj, wind_speed_yj",
                            },
                            {
                                "group": "Wind vectors & 30d anomaly",
                                "count": len(
                                    [
                                        c
                                        for c in feat_cols
                                        if c
                                        in {"wind_u", "wind_v", "wind_speed_anom_30d"}
                                    ]
                                ),
                                "examples": "wind_u, wind_v, wind_speed_anom_30d",
                            },
                            {
                                "group": "Cyclical calendar & interactions",
                                "count": len(
                                    [
                                        c
                                        for c in feat_cols
                                        if c.startswith(("hour_", "month_"))
                                        and c != "hours_since_last_rain"
                                    ]
                                ),
                                "examples": "hour_sin, hour_cos, month_sin, month_cos, hour_sin_x_month_sin",
                            },
                            {
                                "group": "Causal lags (1..48h)",
                                "count": len([c for c in feat_cols if "_lag_" in c]),
                                "examples": "aqi_lag_1h, aqi_lag_24h, temp_lag_48h, pm25_lag_24h",
                            },
                            {
                                "group": "Rolling stats & rain recency",
                                "count": len(
                                    [
                                        c
                                        for c in feat_cols
                                        if "_roll_" in c or c == "hours_since_last_rain"
                                    ]
                                ),
                                "examples": "aqi_roll_mean_24h, aqi_roll_std_24h, rain_mm_roll_sum_24h, hours_since_last_rain",
                            },
                            {
                                "group": "Short-term changes",
                                "count": len([c for c in feat_cols if "_diff_" in c]),
                                "examples": "aqi_diff_1h, temp_diff_1h, pressure_diff_3h",
                            },
                        ]
                        preview_cols = [
                            "time",
                            "aqi",
                            "pm25",
                            "temp",
                            "humidity",
                            "wind_speed",
                            "rain_mm",
                            "raining",
                        ]
                        clean_preview = [
                            {
                                k: (
                                    str(v)[:19]
                                    if k == "time"
                                    else round(float(v), 2)
                                    if isinstance(v, float)
                                    else v
                                )
                                for k, v in row.items()
                            }
                            for row in clean_df.select(preview_cols)
                            .head(5)
                            .iter_rows(named=True)
                        ]
                        base_preview_cols = ["time", "wind_u", "wind_v"]
                        if "pm25_log" in base_df.columns:
                            base_preview_cols.append("pm25_log")
                        if "pm25_yj" in base_df.columns:
                            base_preview_cols.append("pm25_yj")
                        base_preview_cols.extend(
                            ["hour_sin", "month_cos", "aqi_band", "wind_speed_anom_30d"]
                        )
                        base_preview = [
                            {
                                k: (
                                    str(v)[:19]
                                    if k == "time"
                                    else round(float(v), 3)
                                    if isinstance(v, float)
                                    else v
                                )
                                for k, v in row.items()
                            }
                            for row in base_df.select(base_preview_cols)
                            .head(5)
                            .iter_rows(named=True)
                        ]
                        yj_path = proc_dir / "yeojohnson_lambdas.json"
                        yj_rows: list[dict[str, Any]] = []
                        if yj_path.exists():
                            from scipy.stats import skew as scipy_skew

                            yj_lambdas = json.loads(yj_path.read_text(encoding="utf-8"))
                            for col, lmbda in yj_lambdas.items():
                                if (
                                    col in base_df.columns
                                    and f"{col}_yj" in base_df.columns
                                ):
                                    raw_s = float(
                                        scipy_skew(base_df[col].drop_nulls().to_numpy())
                                    )
                                    yj_s = float(
                                        scipy_skew(
                                            base_df[f"{col}_yj"].drop_nulls().to_numpy()
                                        )
                                    )
                                    log_s = (
                                        round(
                                            float(
                                                scipy_skew(
                                                    base_df[f"{col}_log"]
                                                    .drop_nulls()
                                                    .to_numpy()
                                                )
                                            ),
                                            3,
                                        )
                                        if f"{col}_log" in base_df.columns
                                        else None
                                    )
                                    yj_rows.append(
                                        {
                                            "col": col,
                                            "lmbda": round(float(lmbda), 4),
                                            "raw_skew": round(raw_s, 3),
                                            "log_skew": log_s,
                                            "yj_skew": round(yj_s, 3),
                                        }
                                    )
                        artifacts = [
                            {
                                "path": str(p.relative_to(self.root)),
                                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                            }
                            for p in sorted(proc_dir.rglob("*"))
                            if p.is_file()
                        ]
                        context = {
                            "generated_at": datetime.now(UTC).strftime(
                                "%Y-%m-%d %H:%M UTC"
                            ),
                            "clean_rows": clean_df.height,
                            "clean_cols": clean_df.width,
                            "base_cols": base_df.width,
                            "bound_fixes": results["p1"]["bound_fixes"],
                            "bound_fixes_total": sum(
                                results["p1"]["bound_fixes"].values()
                            ),
                            "ffill_stats": results["p1"]["ffill_stats"],
                            "dropped_reasons": manifest.get("dropped_reasons", {}),
                            "skew_method": active_skew,
                            "log_col_count": len(self.cfg["features"]["log1p_cols"]),
                            "yj_col_count": len(
                                self.cfg["features"].get("yeojohnson_cols", [])
                            ),
                            "yeojohnson_rows": yj_rows,
                            "feature_count": len(feat_cols),
                            "target_count": len(TARGET_COLS),
                            "feature_groups": feature_groups,
                            "clean_preview": clean_preview,
                            "base_preview_cols": base_preview_cols,
                            "base_preview": base_preview,
                            "artifacts": artifacts,
                            "cfg": self.cfg,
                            "readiness": results["p3"]["readiness"],
                            "pushed_count": pushed_count,
                            "parity": parity,
                            "splits_meta": results["p4"]["splits_meta"],
                            "baseline": results["p4"]["baseline"],
                            "plots": plots,
                            "insights": {
                                "wind_train_med": round(ws_tr, 2),
                                "wind_test_med": round(ws_te, 2),
                                "wind_shift_pct": round(
                                    100.0 * (ws_te - ws_tr) / max(ws_tr, 1e-6), 1
                                ),
                                "aqi_train_med": round(aqi_tr, 1),
                                "aqi_test_med": round(aqi_te, 1),
                                "aqi_shift_pct": round(
                                    100.0 * (aqi_te - aqi_tr) / max(aqi_tr, 1e-6), 1
                                ),
                            },
                        }
                        self.generator.render("README.md.j2", context, self.readme_path)
                        self.logger.info(f"Generated {self.readme_path}")

            self.logger.info(
                f"Preprocessing ({stage}) completed in {eta.format_duration(eta.elapsed_seconds())}"
            )
            results["plots"] = plots
            results["pushed_count"] = pushed_count
            return results
        except Exception as exc:
            log_exception(
                self.logger, exc, context=f"Preprocessing stage '{stage}' failed"
            )
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f"Preprocessing stage '{stage}' failed: {exc}") from exc

    def _render_plots(self, results: dict[str, Any], eta: ETATracker) -> dict[str, str]:
        from preprocessing.plots.charts import (
            plot_p1_archive_vs_live,
            plot_p1_overview,
            plot_p2_log1p_histograms,
            plot_p2_wind_vectors,
            plot_p2_yeojohnson_histograms,
            plot_p3_row_nulls,
            plot_p3_single_target,
        )
        from preprocessing.plots.charts_splits import (
            plot_p4_baseline_rmse,
            plot_p4_rows_per_month,
            plot_p4_split_distributions,
            plot_p4_splits,
        )
        from preprocessing.stages.features_lag import TARGET_COLS

        self.assets_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[tuple[str, str, Any]] = []
        if "p1" in results:
            jobs.append(
                (
                    "p1_overview",
                    "Plot: clean hourly overview",
                    lambda: plot_p1_overview(
                        results["p1"]["clean"],
                        results["p1"]["archive_end"],
                        results["p1"]["gap_times"],
                        results["p1"]["snapped_times"],
                        self.assets_dir / "p1_overview.png",
                    ),
                )
            )
            jobs.append(
                (
                    "p1_parity",
                    "Plot: archive vs live",
                    lambda: plot_p1_archive_vs_live(
                        results["p1"]["raw_aligned"],
                        results["p1"]["live_aligned"],
                        self.assets_dir / "p1_archive_vs_live.png",
                    ),
                )
            )
        if "p2" in results:
            p2_df = results["p2"]
            log_cols = list(self.cfg["features"]["log1p_cols"])
            yj_cols = list(self.cfg["features"].get("yeojohnson_cols", []))
            if any(f"{c}_log" in p2_df.columns for c in log_cols):
                jobs.append(
                    (
                        "p2_log1p",
                        "Plot: log1p histograms",
                        lambda: plot_p2_log1p_histograms(
                            p2_df, log_cols, self.assets_dir / "p2_log1p_histograms.png"
                        ),
                    )
                )
            if any(f"{c}_yj" in p2_df.columns for c in yj_cols):
                yj_path = (
                    self.root
                    / self.cfg["paths"]["processed_dir"]
                    / "yeojohnson_lambdas.json"
                )
                yj_lambdas = (
                    json.loads(yj_path.read_text(encoding="utf-8"))
                    if yj_path.exists()
                    else {}
                )
                jobs.append(
                    (
                        "p2_yj",
                        "Plot: Yeo-Johnson histograms",
                        lambda: plot_p2_yeojohnson_histograms(
                            p2_df,
                            yj_cols,
                            yj_lambdas,
                            self.assets_dir / "p2_yeojohnson_histograms.png",
                        ),
                    )
                )
            jobs.append(
                (
                    "p2_wind",
                    "Plot: wind vectors",
                    lambda: plot_p2_wind_vectors(
                        p2_df, self.assets_dir / "p2_wind_vectors.png"
                    ),
                )
            )
        if "p3" in results:
            non_cond = [c for c in TARGET_COLS if c != "y_rain_wet"]
            jobs.append(
                (
                    "p3_aqi_target",
                    "Plot: AQI vs t+24",
                    lambda: plot_p3_single_target(
                        results["p3"]["tabular"],
                        "aqi",
                        "y_aqi",
                        self.assets_dir / "p3_aqi_vs_target.png",
                    ),
                )
            )
            jobs.append(
                (
                    "p3_temp_target",
                    "Plot: Temp vs t+24",
                    lambda: plot_p3_single_target(
                        results["p3"]["tabular"],
                        "temp",
                        "y_temp",
                        self.assets_dir / "p3_temp_vs_target.png",
                    ),
                )
            )
            jobs.append(
                (
                    "p3_nulls",
                    "Plot: row nulls",
                    lambda: plot_p3_row_nulls(
                        results["p3"]["tabular"],
                        results["p3"]["feature_cols"],
                        non_cond,
                        self.assets_dir / "p3_row_nulls.png",
                    ),
                )
            )
        if "p4" in results:
            jobs.append(
                (
                    "p4_splits",
                    "Plot: split timeline",
                    lambda: plot_p4_splits(
                        results["p4"]["raw_splits"], self.assets_dir / "p4_splits.png"
                    ),
                )
            )
            jobs.append(
                (
                    "p4_months",
                    "Plot: rows per month",
                    lambda: plot_p4_rows_per_month(
                        results["p4"]["raw_splits"],
                        self.assets_dir / "p4_rows_per_month.png",
                    ),
                )
            )
            jobs.append(
                (
                    "p4_dist",
                    "Plot: split boxplots",
                    lambda: plot_p4_split_distributions(
                        results["p4"]["raw_splits"],
                        self.assets_dir / "p4_split_distributions.png",
                    ),
                )
            )
            jobs.append(
                (
                    "p4_baseline",
                    "Plot: baseline RMSE",
                    lambda: plot_p4_baseline_rmse(
                        results["p4"]["baseline"],
                        self.assets_dir / "p4_baseline_rmse.png",
                    ),
                )
            )

        saved: dict[str, Path] = {}
        for key, label, fn in jobs:
            with eta.step(label):
                saved[key] = fn()
        return {k: str(p.relative_to(self.root)) for k, p in saved.items()}


def run_preprocessing(
    stage: str = "all",
    config_path: Path | None = None,
    log_cols: list[str] | None = None,
    skew_method: str | None = None,
    fetch_live: bool = False,
    skip_plots: bool = False,
    write_readme: bool = True,
    push: bool = False,
    push_all: bool = False,
    use_rich: bool = True,
) -> dict[str, Any]:
    runner = PreprocessRunner(
        config_path=config_path,
        skip_plots=skip_plots,
        write_readme=write_readme,
        use_rich=use_rich,
    )
    return runner.run(
        stage=stage,
        log_cols=log_cols,
        skew_method=skew_method,
        fetch_live=fetch_live,
        push=push,
        push_all=push_all,
    )
