from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from common.config import ASSETS_DIR, PROJECT_ROOT
from common.eta import ETATracker
from common.exceptions import PipelineError
from common.jinja import ReadmeGenerator
from common.logging import log_exception, setup_logging
from eda.analysis.distributions import aqi_band_summary, log1p_skew_comparison, monthly_rain_rate
from eda.analysis.quality import audit_physical_bounds, spike_summary
from eda.analysis.relationships import near_duplicate_pairs, split_drift_summary
from eda.analysis.temporal import diurnal_and_seasonal_summary, lag_autocorr_summary, yoy_smog_summary
from eda.core.constants import AQ_COLS, SKEWED_COLS, SPIKE_COLS, TARGETS, WEATHER_COLS
from eda.core.loader import fill_nans, find_time_gaps, get_missing_cols, load_raw_dataset
from eda.plots.charts import (
    plot_categorical_bins,
    plot_log1p_distributions,
    plot_numeric_distributions,
    plot_qq_grid,
    plot_spikes_overview,
    plot_time_continuity,
)
from eda.plots.charts_rel import (
    plot_corr_heatmaps,
    plot_lag_heatmap,
    plot_lagged_cross_corr,
    plot_leakage_matrix,
    plot_operational_checks,
)
from eda.plots.charts_temporal import (
    plot_acf_correlogram,
    plot_rolling_stationarity,
    plot_seasonal_daily_profiles,
    plot_temporal_profiles,
    plot_yoy_smog,
)


class EDARunner:
    def __init__(
        self,
        raw_dir: Path | None = None,
        assets_dir: Path | None = None,
        readme_path: Path | None = None,
        skip_plots: bool = False,
        write_readme: bool = True,
    ) -> None:
        self.logger = setup_logging("eda")
        self.raw_dir = raw_dir
        self.assets_dir = assets_dir or (ASSETS_DIR / "eda")
        self.readme_path = readme_path or (PROJECT_ROOT / "eda" / "README.md")
        self.skip_plots = skip_plots
        self.write_readme = write_readme
        total = 5 + (0 if skip_plots else 18) + (1 if write_readme else 0)
        self.eta = ETATracker(total_steps=total)
        self.generator = ReadmeGenerator(PROJECT_ROOT / "eda" / "templates")

    def run(self, cols: list[str] | None = None) -> dict[str, Any]:
        try:
            with self.eta.step("Loading raw archive dataset..."):
                raw = load_raw_dataset(self.raw_dir)
                missing = get_missing_cols(raw)
                gaps = find_time_gaps(raw)
                clean = fill_nans(raw, limit=3)

            with self.eta.step("Running physical bounds and spike audits..."):
                bounds = audit_physical_bounds(clean)
                spike_cols = cols or SPIKE_COLS
                spikes = spike_summary(clean, spike_cols)

            with self.eta.step("Computing distributions, skew, and target summaries..."):
                skew_cols = [c for c in (cols or SKEWED_COLS) if c in clean.columns]
                log1p_skew = log1p_skew_comparison(clean, skew_cols)
                aqi_bands = aqi_band_summary(clean)
                rain_monthly = monthly_rain_rate(clean)

            with self.eta.step("Computing temporal profiles and lag autocorrelation..."):
                temp_cols = cols or (AQ_COLS[:4] + WEATHER_COLS[:3])
                temporal = diurnal_and_seasonal_summary(clean, temp_cols)
                autocorr = lag_autocorr_summary(clean, ["aqi", "pm25", "o3", "temp", "wind_speed"])
                yoy_smog = yoy_smog_summary(clean, "aqi")

            with self.eta.step("Computing correlations and chronological drift..."):
                all_num = [c for c in clean.columns if c != "time" and clean.schema[c].is_numeric()]
                near_dups = near_duplicate_pairs(clean, all_num)
                drift = split_drift_summary(clean, TARGETS)

            plots: dict[str, str] = {}
            if not self.skip_plots:
                plots = self._render_plots(clean, skew_cols, spike_cols, all_num)

            max_spike_pct = max((float(r["pct"]) for r in spikes), default=0.0)
            temp_spikes = next((int(r["flagged"]) for r in spikes if r["column"] == "temp"), 0)
            aqi_median = round(float(clean["aqi"].median()), 1) if "aqi" in clean.columns else 0.0
            top_band = aqi_bands[0] if aqi_bands else {"band": "N/A", "pct": 0.0}
            rain_peak = max(rain_monthly, key=lambda r: float(r["wet_pct"]), default={"month": 0, "wet_pct": 0.0})
            rain_low = min(rain_monthly, key=lambda r: float(r["wet_pct"]), default={"month": 0, "wet_pct": 0.0})
            rain_overall = round(100.0 * float((clean["rain_mm"] >= 0.1).mean()), 2) if "rain_mm" in clean.columns else 0.0
            max_wk_spread = max((float(r["weekday_spread_pct"]) for r in temporal), default=0.0)
            drifted_cols = [f"{r['column']} (PSI={r['psi_test']})" for r in drift if r["status"] in ("DRIFT", "WATCH")]
            delta_24h = (clean["aqi"].shift(-24) - clean["aqi"]).abs().drop_nulls() if "aqi" in clean.columns else None
            median_aqi_d24 = round(float(delta_24h.median()), 1) if delta_24h is not None and len(delta_24h) else 0.0

            context: dict[str, Any] = {
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "rows": clean.height,
                "cols": clean.width,
                "time_min": str(clean["time"].min()),
                "time_max": str(clean["time"].max()),
                "missing_count": len(missing),
                "gap_count": gaps.height,
                "bound_violations": bounds,
                "bound_total": sum(bounds.values()),
                "spikes": spikes,
                "log1p_skew": log1p_skew,
                "aqi_bands": aqi_bands,
                "rain_monthly": rain_monthly,
                "temporal": temporal,
                "autocorr": autocorr,
                "yoy_smog": yoy_smog,
                "near_duplicates": near_dups,
                "drift": drift,
                "plots": plots,
                "insights": {
                    "max_spike_pct": max_spike_pct,
                    "temp_spikes": temp_spikes,
                    "aqi_median": aqi_median,
                    "top_band": top_band,
                    "rain_overall_pct": rain_overall,
                    "rain_peak_month": rain_peak["month"],
                    "rain_peak_pct": rain_peak["wet_pct"],
                    "rain_low_month": rain_low["month"],
                    "rain_low_pct": rain_low["wet_pct"],
                    "max_weekday_spread_pct": max_wk_spread,
                    "drifted_summary": ", ".join(drifted_cols) if drifted_cols else "none",
                    "median_aqi_delta_24h": median_aqi_d24,
                    "near_dup_count": len(near_dups),
                    "yoy_seasons_count": len(yoy_smog),
                },
            }

            if self.write_readme:
                with self.eta.step("Rendering eda/README.md via Jinja2..."):
                    self.generator.render("README.md.j2", context, self.readme_path)
                    self.logger.info(f"Generated {self.readme_path}")

            self.logger.info(f"EDA completed in {self.eta.format_duration(self.eta.elapsed_seconds())}")
            return context
        except Exception as exc:
            log_exception(self.logger, exc, context="EDA pipeline failed")
            if isinstance(exc, PipelineError):
                raise
            raise PipelineError(f"EDA pipeline failed: {exc}") from exc

    def _render_plots(
        self,
        clean: Any,
        skew_cols: list[str],
        spike_cols: list[str],
        all_num: list[str],
    ) -> dict[str, str]:
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[tuple[str, str, Any]] = [
            ("time_continuity", "Plot: daily continuity", lambda: plot_time_continuity(clean, self.assets_dir / "eda_time_continuity.png")),
            ("numeric_dist", "Plot: raw distributions", lambda: plot_numeric_distributions(clean, AQ_COLS + WEATHER_COLS, self.assets_dir / "eda_numeric_distributions.png")),
            ("qq_plots", "Plot: Q-Q plots", lambda: plot_qq_grid(clean, ["aqi", "pm25", "pm10", "co", "o3", "dust", "temp", "humidity", "wind_speed"], self.assets_dir / "eda_qq_plots.png")),
            ("distributions", "Plot: log1p distributions", lambda: plot_log1p_distributions(clean, skew_cols, self.assets_dir / "eda_distributions_log1p.png")),
            ("categorical_bins", "Plot: categorical bins", lambda: plot_categorical_bins(clean, self.assets_dir / "eda_categorical_bins.png")),
            ("spikes", "Plot: rolling-MAD spikes", lambda: plot_spikes_overview(clean, spike_cols, self.assets_dir / "eda_spikes_overview.png")),
            ("temporal_aq", "Plot: AQ temporal profiles", lambda: plot_temporal_profiles(clean, AQ_COLS, self.assets_dir / "eda_temporal_aq.png", "Air Quality Temporal Profiles — Median, IQR & 10–90%")),
            ("temporal_weather", "Plot: weather temporal profiles", lambda: plot_temporal_profiles(clean, WEATHER_COLS, self.assets_dir / "eda_temporal_weather.png", "Weather Temporal Profiles — Median, IQR & 10–90%")),
            ("seasonal_daily", "Plot: seasonal daily profiles", lambda: plot_seasonal_daily_profiles(clean, ["aqi", "pm25", "o3", "dust", "temp", "wind_speed"], self.assets_dir / "eda_seasonal_daily.png")),
            ("yoy_smog", "Plot: YoY smog comparison", lambda: plot_yoy_smog(clean, ["aqi", "pm25", "co", "aod", "wind_speed"], self.assets_dir / "eda_yoy_smog.png")),
            ("acf_pacf", "Plot: ACF correlogram", lambda: plot_acf_correlogram(clean, ["aqi", "pm25", "o3", "temp", "wind_speed"], self.assets_dir / "eda_acf_correlogram.png")),
            ("rolling_aq", "Plot: AQ rolling stationarity", lambda: plot_rolling_stationarity(clean, AQ_COLS, self.assets_dir / "eda_rolling_aq.png")),
            ("rolling_weather", "Plot: weather rolling stationarity", lambda: plot_rolling_stationarity(clean, WEATHER_COLS, self.assets_dir / "eda_rolling_weather.png")),
            ("correlation", "Plot: Pearson & Spearman heatmaps", lambda: plot_corr_heatmaps(clean, all_num[:18], self.assets_dir / "eda_corr_heatmaps.png")),
            ("lagged_corr", "Plot: lagged cross-correlation", lambda: plot_lagged_cross_corr(clean, "aqi", ["wind_speed", "humidity", "pressure", "temp", "rain_mm", "cloud_cover"], self.assets_dir / "eda_lagged_corr.png")),
            ("lag_heatmap", "Plot: lag heatmap", lambda: plot_lag_heatmap(clean, "aqi", ["wind_speed", "humidity", "pressure", "temp", "rain_mm", "cloud_cover"], self.assets_dir / "eda_lag_heatmap.png")),
            ("leakage_matrix", "Plot: leakage matrix", lambda: plot_leakage_matrix(self.assets_dir / "eda_leakage_matrix.png")),
            ("operational", "Plot: operational rain & AQI checks", lambda: plot_operational_checks(clean, self.assets_dir / "eda_operational_checks.png")),
        ]
        mapping: dict[str, Path] = {}
        for key, label, fn in jobs:
            with self.eta.step(label):
                mapping[key] = fn()
        return {k: str(p.relative_to(PROJECT_ROOT)) for k, p in mapping.items()}


def run_eda(
    raw_dir: Path | None = None,
    cols: list[str] | None = None,
    skip_plots: bool = False,
    write_readme: bool = True,
) -> dict[str, Any]:
    runner = EDARunner(raw_dir=raw_dir, skip_plots=skip_plots, write_readme=write_readme)
    return runner.run(cols=cols)
