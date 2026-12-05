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
    plot_p1_archive_vs_live,
    plot_p1_overview,
    plot_p2_log1p_histograms,
    plot_p2_wind_vectors,
    plot_p3_row_nulls,
    plot_p3_single_target,
)
from preprocessing.plots.charts_splits import (
    plot_p4_baseline_rmse,
    plot_p4_rows_per_month,
    plot_p4_split_distributions,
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
        plot_counts = {"p1": 2, "p2": 2, "p3": 3, "p4": 4}
        n_plots = 0 if self.skip_plots else sum(plot_counts[s] for s in stages)
        total = len(stages) + n_plots + (1 if push else 0) + (1 if self.write_readme and stage == "all" else 0)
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
                plots = self._render_plots(results, eta)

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
                    tr_df = results["p4"]["raw_splits"]["train"]
                    te_df = results["p4"]["raw_splits"]["test"]
                    ws_tr = float(tr_df["wind_speed"].median())
                    ws_te = float(te_df["wind_speed"].median())
                    aqi_tr = float(tr_df["aqi"].median())
                    aqi_te = float(te_df["aqi"].median())
                    context = {
                        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                        "stage": stage,
                        "clean_rows": results["p1"]["clean"].height,
                        "bound_fixes_total": sum(results["p1"]["bound_fixes"].values()),
                        "ffill_stats": results["p1"]["ffill_stats"],
                        "log_col_count": len(self.cfg["features"]["log1p_cols"]),
                        "feature_count": len(results["p4"]["feature_cols"]),
                        "target_count": len(TARGET_COLS),
                        "readiness": results["p3"]["readiness"],
                        "pushed_count": pushed_count,
                        "parity": parity,
                        "splits_meta": results["p4"]["splits_meta"],
                        "baseline": results["p4"]["baseline"],
                        "plots": plots,
                        "insights": {
                            "wind_train_med": round(ws_tr, 2),
                            "wind_test_med": round(ws_te, 2),
                            "wind_shift_pct": round(100.0 * (ws_te - ws_tr) / max(ws_tr, 1e-6), 1),
                            "aqi_train_med": round(aqi_tr, 1),
                            "aqi_test_med": round(aqi_te, 1),
                            "aqi_shift_pct": round(100.0 * (aqi_te - aqi_tr) / max(aqi_tr, 1e-6), 1),
                        },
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

    def _render_plots(self, results: dict[str, Any], eta: ETATracker) -> dict[str, str]:
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[tuple[str, str, Any]] = []
        if "p1" in results:
            jobs.append(("p1_overview", "Plot P1: overview", lambda: plot_p1_overview(results["p1"]["clean"], results["p1"]["archive_end"], results["p1"]["gap_times"], results["p1"]["snapped_times"], self.assets_dir / "p1_overview.png")))
            jobs.append(("p1_parity", "Plot P1: archive vs live", lambda: plot_p1_archive_vs_live(results["p1"]["raw_aligned"], results["p1"]["live_aligned"], self.assets_dir / "p1_archive_vs_live.png")))
        if "p2" in results:
            jobs.append(("p2_log1p", "Plot P2: log1p histograms", lambda: plot_p2_log1p_histograms(results["p2"], list(self.cfg["features"]["log1p_cols"]), self.assets_dir / "p2_log1p_histograms.png")))
            jobs.append(("p2_wind", "Plot P2: wind vectors", lambda: plot_p2_wind_vectors(results["p2"], self.assets_dir / "p2_wind_vectors.png")))
        if "p3" in results:
            non_cond = [c for c in TARGET_COLS if c != "y_rain_wet"]
            jobs.append(("p3_aqi_target", "Plot P3: AQI vs t+24", lambda: plot_p3_single_target(results["p3"]["tabular"], "aqi", "y_aqi", self.assets_dir / "p3_aqi_vs_target.png")))
            jobs.append(("p3_temp_target", "Plot P3: Temp vs t+24", lambda: plot_p3_single_target(results["p3"]["tabular"], "temp", "y_temp", self.assets_dir / "p3_temp_vs_target.png")))
            jobs.append(("p3_nulls", "Plot P3: row nulls", lambda: plot_p3_row_nulls(results["p3"]["tabular"], results["p3"]["feature_cols"], non_cond, self.assets_dir / "p3_row_nulls.png")))
        if "p4" in results:
            jobs.append(("p4_splits", "Plot P4: split timeline", lambda: plot_p4_splits(results["p4"]["raw_splits"], self.assets_dir / "p4_splits.png")))
            jobs.append(("p4_months", "Plot P4: rows per month", lambda: plot_p4_rows_per_month(results["p4"]["raw_splits"], self.assets_dir / "p4_rows_per_month.png")))
            jobs.append(("p4_dist", "Plot P4: split boxplots", lambda: plot_p4_split_distributions(results["p4"]["raw_splits"], self.assets_dir / "p4_split_distributions.png")))
            jobs.append(("p4_baseline", "Plot P4: baseline RMSE", lambda: plot_p4_baseline_rmse(results["p4"]["baseline"], self.assets_dir / "p4_baseline_rmse.png")))

        saved: dict[str, Path] = {}
        for key, label, fn in jobs:
            with eta.step(label):
                saved[key] = fn()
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
