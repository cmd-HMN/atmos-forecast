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
    plot_correlation_heatmap,
    plot_log1p_distributions,
    plot_spikes_overview,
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
        total = 5 + (0 if skip_plots else 1) + (1 if write_readme else 0)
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
                with self.eta.step("Generating EDA plots into assets/eda/..."):
                    plots = self._render_plots(clean, skew_cols, spike_cols, all_num)

            context: dict[str, Any] = {
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "rows": clean.height,
                "cols": clean.width,
                "time_min": str(clean["time"].min()),
                "time_max": str(clean["time"].max()),
                "missing_count": len(missing),
                "gap_count": gaps.height,
                "bound_violations": bounds,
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
        mapping = {
            "distributions": plot_log1p_distributions(clean, skew_cols, self.assets_dir / "distributions_log1p.png"),
            "spikes": plot_spikes_overview(clean, spike_cols, self.assets_dir / "spikes_overview.png"),
            "temporal": plot_temporal_profiles(clean, ["aqi", "pm25", "temp", "wind_speed"], self.assets_dir / "temporal_profiles.png"),
            "yoy_smog": plot_yoy_smog(clean, self.assets_dir / "yoy_smog.png"),
            "correlation": plot_correlation_heatmap(clean, all_num[:16], self.assets_dir / "correlation_heatmap.png"),
        }
        return {k: str(p.relative_to(PROJECT_ROOT)) for k, p in mapping.items()}


def run_eda(
    raw_dir: Path | None = None,
    cols: list[str] | None = None,
    skip_plots: bool = False,
    write_readme: bool = True,
) -> dict[str, Any]:
    runner = EDARunner(raw_dir=raw_dir, skip_plots=skip_plots, write_readme=write_readme)
    return runner.run(cols=cols)
