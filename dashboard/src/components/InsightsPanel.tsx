import { useEffect, useMemo, useState } from "react";
import { ChevronLeft, ChevronRight, X, ZoomIn } from "lucide-react";

import type { InsightsPayload } from "../api";
import { formatNumber } from "../lib/format";

interface InsightsPanelProps {
  insights: InsightsPayload | null;
  insightsError?: string;
}

const TARGET_SHORT_LABELS: Record<string, string> = {
  y_aqi: "AQI",
  y_temp: "Temperature",
  y_humidity: "Humidity",
  y_uv_index: "UV Index",
  y_wind_speed: "Wind Speed",
  y_rain_wet: "Rain (Wet)",
  y_rain_wet_mm: "Rain (Wet)",
};

type EdaCategory = "all" | "temporal" | "distributions" | "lags" | "quality";

interface ChartMeta {
  url: string;
  filename: string;
  title: string;
  caption: string;
  category: Exclude<EdaCategory, "all">;
}

const EDA_META: Record<
  string,
  { title: string; caption: string; category: Exclude<EdaCategory, "all"> }
> = {
  "eda_yoy_smog.png": {
    title: "Year-over-Year Winter Smog",
    caption: "Multi-year Lahore AQI surges across consecutive Oct–Feb seasons",
    category: "temporal",
  },
  "eda_temporal_aq.png": {
    title: "Air Quality Time Series",
    caption: "Hourly AQI, PM2.5, PM10, and trace gases over 4.32 years",
    category: "temporal",
  },
  "eda_temporal_weather.png": {
    title: "Meteorology Time Series",
    caption: "Hourly temperature, humidity, wind, UV, and precipitation",
    category: "temporal",
  },
  "eda_seasonal_daily.png": {
    title: "Diurnal & Seasonal Cycles",
    caption: "Hour-of-day and monthly profiles driving sin/cos features",
    category: "temporal",
  },
  "eda_mstl_components.png": {
    title: "MSTL Decomposition",
    caption: "Trend, daily/annual seasonality, and residual noise",
    category: "temporal",
  },
  "eda_rolling_aq.png": {
    title: "Rolling Air-Quality Windows",
    caption: "Rolling means and volatility across pollutant series",
    category: "temporal",
  },
  "eda_rolling_weather.png": {
    title: "Rolling Weather Windows",
    caption: "Rolling temperature, humidity, and wind regimes",
    category: "temporal",
  },
  "eda_spikes_overview.png": {
    title: "Extreme Hazard Spikes",
    caption: "Real dust storms, monsoon gusts, and thermal inversions",
    category: "temporal",
  },
  "eda_numeric_distributions.png": {
    title: "Raw Feature Distributions",
    caption: "Skewness and heavy tails across all numeric sensors",
    category: "distributions",
  },
  "eda_distributions_yj_log1p.png": {
    title: "Yeo-Johnson & log1p Transforms",
    caption: "Train-only variance-stabilizing transforms for skewed targets",
    category: "distributions",
  },
  "eda_qq_plots.png": {
    title: "Normality Q-Q Diagnostics",
    caption: "Quantile checks motivating robust losses and tree models",
    category: "distributions",
  },
  "eda_categorical_bins.png": {
    title: "Hazard & Regime Bins",
    caption: "Distribution of EPA AQI bands and wet vs. dry hours",
    category: "distributions",
  },
  "eda_acf_pacf.png": {
    title: "ACF & PACF Autocorrelation",
    caption: "24h and 48h memory peaks guiding lag & 72h sequence windows",
    category: "lags",
  },
  "eda_lag_heatmap.png": {
    title: "Lag Correlation Heatmap",
    caption: "Causal lag strength from t−1h through t−72h",
    category: "lags",
  },
  "eda_lagged_corr.png": {
    title: "Cross-Metric Lagged Correlations",
    caption: "Lead-lag relationships between meteorology and AQI",
    category: "lags",
  },
  "eda_corr_heatmaps.png": {
    title: "Feature Correlation Matrix",
    caption: "Multicollinearity diagnostics across pollutants and weather",
    category: "lags",
  },
  "eda_leakage_matrix.png": {
    title: "Leakage Guard Matrix",
    caption: "Verification that zero contemporaneous or future leaks exist",
    category: "quality",
  },
  "eda_time_continuity.png": {
    title: "Hourly UTC Continuity",
    caption: "37,824 strictly contiguous UTC hours with 0.00% missingness",
    category: "quality",
  },
  "eda_operational_checks.png": {
    title: "Physical & Operational Checks",
    caption: "Bounds validation for nighttime UV, gusts, and sensor floors",
    category: "quality",
  },
};

const MODEL_CHART_META: Record<string, { title: string; caption: string }> = {
  "shap_global_importance.png": {
    title: "SHAP Global Feature Importance",
    caption: "Mean |SHAP| attributions across all forecasted targets",
  },
  "shap_beeswarm_aqi.png": {
    title: "SHAP Beeswarm — AQI",
    caption: "Signed feature impact distribution for 24h AQI delta",
  },
  "shap_local_latest.png": {
    title: "SHAP Local Waterfall (Latest)",
    caption: "Feature-by-feature push on the latest forecast window",
  },
  "lime_local_latest.png": {
    title: "LIME Local Explanation (Latest)",
    caption: "Local linear surrogate weights on the latest forecast",
  },
  "shap_vs_lime_agreement.png": {
    title: "SHAP vs. LIME Agreement",
    caption: "Top-K feature overlap between SHAP and LIME across targets",
  },
  "champion_vs_persistence.png": {
    title: "Champion vs. 24h Persistence",
    caption: "Per-target test RMSE reduction over naive persistence",
  },
  "prophet_components_aqi.png": {
    title: "Prophet Components — AQI",
    caption: "Decomposed trend, daily, and yearly seasonality",
  },
  "deep_forecast_traces.png": {
    title: "Deep Sequence Forecast Traces",
    caption: "72h-window neural predictions against observed test traces",
  },
  "statistical_forecast_traces.png": {
    title: "Statistical Forecast Traces",
    caption: "Fourier Ridge and ProphetExog test trajectories",
  },
  "baseline_leaderboard_rmse.png": {
    title: "Baseline Family RMSE Leaderboard",
    caption: "Linear / Ridge v1–v4 benchmark against persistence",
  },
  "statistical_leaderboard_rmse.png": {
    title: "Statistical Family RMSE Leaderboard",
    caption: "Fourier OLS, Fourier Ridge, and Prophet benchmarks",
  },
  "deep_leaderboard_rmse.png": {
    title: "Deep Family RMSE Leaderboard",
    caption: "Sequence architectures and deep ensembles on test split",
  },
};

const EDA_CATEGORY_LABELS: Array<{ id: EdaCategory; label: string }> = [
  { id: "all", label: "All charts" },
  { id: "temporal", label: "Temporal & Smog" },
  { id: "distributions", label: "Distributions" },
  { id: "lags", label: "Lags & Correlation" },
  { id: "quality", label: "Leakage & Quality" },
];

function filenameFromUrl(url: string): string {
  const parts = url.split("/");
  return parts[parts.length - 1] ?? url;
}

function humanizeFilename(filename: string): string {
  return filename
    .replace(/\.[a-z0-9]+$/i, "")
    .replace(/^(eda|shap|lime)_/i, "")
    .replace(/_/g, " ")
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function targetShortLabel(key: string): string {
  return TARGET_SHORT_LABELS[key] ?? key.replace(/^y_/, "").replace(/_/g, " ");
}

export function InsightsPanel({
  insights,
  insightsError,
}: InsightsPanelProps) {
  const targetKeys = useMemo(() => {
    const keys = new Set<string>();
    for (const k of Object.keys(insights?.shap?.targets ?? {})) keys.add(k);
    for (const k of Object.keys(insights?.lime?.targets ?? {})) keys.add(k);
    return [...keys];
  }, [insights]);

  const [selectedTarget, setSelectedTarget] = useState<string>("y_aqi");
  const activeTarget = targetKeys.includes(selectedTarget)
    ? selectedTarget
    : (targetKeys[0] ?? "y_aqi");

  const [localMode, setLocalMode] = useState<"shap" | "lime">("shap");
  const [edaCategory, setEdaCategory] = useState<EdaCategory>("all");
  const [lightbox, setLightbox] = useState<{
    items: Array<{ url: string; title: string; caption: string }>;
    index: number;
  } | null>(null);

  useEffect(() => {
    if (!lightbox) return;
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setLightbox(null);
      } else if (event.key === "ArrowRight") {
        setLightbox((prev) =>
          prev
            ? { ...prev, index: (prev.index + 1) % prev.items.length }
            : null,
        );
      } else if (event.key === "ArrowLeft") {
        setLightbox((prev) =>
          prev
            ? {
                ...prev,
                index:
                  (prev.index - 1 + prev.items.length) % prev.items.length,
              }
            : null,
        );
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [lightbox]);

  const shapTarget = insights?.shap?.targets?.[activeTarget] ?? null;
  const limeTarget = insights?.lime?.targets?.[activeTarget] ?? null;
  const agreementRows = insights?.lime?.agreement ?? [];

  const globalBars = (shapTarget?.global_top ?? []).slice(0, 8);
  const maxGlobal = Math.max(
    ...globalBars.map((item) => Math.abs(item.mean_abs_shap)),
    1e-9,
  );

  const localBars = useMemo(() => {
    if (localMode === "lime") {
      return (limeTarget?.local_top ?? []).slice(0, 8).map((item) => ({
        feature: item.feature,
        value: item.weight,
      }));
    }
    return (shapTarget?.local_top ?? []).slice(0, 8).map((item) => ({
      feature: item.feature,
      value: item.shap_value,
    }));
  }, [limeTarget, localMode, shapTarget]);

  const maxLocal = Math.max(
    ...localBars.map((item) => Math.abs(item.value)),
    1e-9,
  );

  const explainCharts = useMemo(() => {
    const raw = insights?.model_charts ?? [];
    const explainFirst = [...raw].sort((a, b) => {
      const aExplain = /shap|lime/i.test(a) ? 0 : 1;
      const bExplain = /shap|lime/i.test(b) ? 0 : 1;
      return aExplain - bExplain || a.localeCompare(b);
    });
    return explainFirst.map((url) => {
      const filename = filenameFromUrl(url);
      const meta = MODEL_CHART_META[filename];
      return {
        url,
        filename,
        title: meta?.title ?? humanizeFilename(filename),
        caption: meta?.caption ?? "Model diagnostic chart",
      };
    });
  }, [insights]);

  const edaCharts = useMemo<ChartMeta[]>(() => {
    return (insights?.eda_charts ?? []).map((url) => {
      const filename = filenameFromUrl(url);
      const meta = EDA_META[filename];
      return {
        url,
        filename,
        title: meta?.title ?? humanizeFilename(filename),
        caption: meta?.caption ?? "Exploratory data analysis chart",
        category: meta?.category ?? "temporal",
      };
    });
  }, [insights]);

  const filteredEdaCharts =
    edaCategory === "all"
      ? edaCharts
      : edaCharts.filter((chart) => chart.category === edaCategory);

  const openLightbox = (
    items: Array<{ url: string; title: string; caption: string }>,
    index: number,
  ) => {
    setLightbox({ items, index });
  };

  return (
    <div className="panel-stack models-panel insights-panel">
      {insightsError && (
        <div className="inline-error">
          Insights feed unavailable: {insightsError}
        </div>
      )}

      <section className="models-section" style={{ animationDelay: "0ms" }}>
        <div className="models-section__head">
          <div>
            <h2 className="section-title">SHAP &amp; LIME Explainability</h2>
            <p className="section-sub">
              {insights?.shap?.model_key
                ? `${insights.shap.model_key} (${insights.shap.dataset_variant ?? "tab_scaled"}) · global & local causal feature attributions`
                : "Global SHAP importance and local SHAP/LIME feature attributions"}
            </p>
          </div>
          {targetKeys.length > 0 && (
            <div
              className="pill-group"
              role="group"
              aria-label="Select explained target"
            >
              {targetKeys.map((key) => (
                <button
                  key={key}
                  type="button"
                  className={`pill ${activeTarget === key ? "is-active" : ""}`}
                  aria-pressed={activeTarget === key}
                  onClick={() => setSelectedTarget(key)}
                >
                  {targetShortLabel(key)}
                </button>
              ))}
            </div>
          )}
        </div>

        {globalBars.length === 0 && localBars.length === 0 ? (
          <div className="empty-inline">
            No SHAP or LIME summaries were returned by <code>/api/insights</code>.
          </div>
        ) : (
          <div className="insights-xai-grid">
            <article className="insights-card">
              <div className="insights-card__head">
                <div>
                  <span className="insights-card__eyebrow">Global · SHAP</span>
                  <h3 className="insights-card__title">
                    {shapTarget?.title ?? targetShortLabel(activeTarget)}
                  </h3>
                </div>
                <span className="insights-badge">
                  {shapTarget?.explainer ?? "Mean |SHAP|"}
                </span>
              </div>
              <div className="xai-bars">
                {globalBars.map((item) => {
                  const pct = Math.max(
                    4,
                    (Math.abs(item.mean_abs_shap) / maxGlobal) * 100,
                  );
                  return (
                    <div key={item.feature} className="xai-bar-row">
                      <span className="xai-bar-row__label mono">
                        {item.feature}
                      </span>
                      <div className="xai-bar-row__track">
                        <div
                          className="xai-bar-row__fill"
                          style={{ width: `${pct.toFixed(1)}%` }}
                        />
                      </div>
                      <span className="xai-bar-row__val mono">
                        {formatNumber(item.mean_abs_shap, 3)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </article>

            <article className="insights-card">
              <div className="insights-card__head">
                <div>
                  <span className="insights-card__eyebrow">
                    Local · Latest Window
                  </span>
                  <h3 className="insights-card__title">
                    {localMode === "shap"
                      ? "SHAP Signed Push"
                      : "LIME Local Surrogate"}
                  </h3>
                </div>
                <div
                  className="pill-group"
                  role="group"
                  aria-label="Toggle local explainer"
                >
                  <button
                    type="button"
                    className={`pill ${localMode === "shap" ? "is-active" : ""}`}
                    aria-pressed={localMode === "shap"}
                    onClick={() => setLocalMode("shap")}
                  >
                    SHAP
                  </button>
                  <button
                    type="button"
                    className={`pill ${localMode === "lime" ? "is-active" : ""}`}
                    aria-pressed={localMode === "lime"}
                    onClick={() => setLocalMode("lime")}
                  >
                    LIME
                  </button>
                </div>
              </div>
              <div className="xai-bars">
                {localBars.map((item) => {
                  const pct = Math.max(
                    4,
                    (Math.abs(item.value) / maxLocal) * 100,
                  );
                  const positive = item.value >= 0;
                  return (
                    <div key={item.feature} className="xai-bar-row">
                      <span className="xai-bar-row__label mono">
                        {item.feature}
                      </span>
                      <div className="xai-bar-row__track">
                        <div
                          className={`xai-bar-row__fill ${
                            positive ? "is-pos" : "is-neg"
                          }`}
                          style={{ width: `${pct.toFixed(1)}%` }}
                        />
                      </div>
                      <span
                        className={`xai-bar-row__val mono ${
                          positive ? "is-pos" : "is-neg"
                        }`}
                      >
                        {positive ? "+" : ""}
                        {formatNumber(item.value, 3)}
                      </span>
                    </div>
                  );
                })}
              </div>
            </article>
          </div>
        )}
      </section>

      {agreementRows.length > 0 && (
        <section className="models-section" style={{ animationDelay: "70ms" }}>
          <div className="models-section__head">
            <div>
              <h2 className="section-title">SHAP vs. LIME Cross-Method Agreement</h2>
              <p className="section-sub">
                Top-K feature overlap verifying explanation consistency across all six forecast targets
              </p>
            </div>
          </div>
          <div className="models-table-wrap">
            <table className="models-table">
              <thead>
                <tr>
                  <th scope="col">Target</th>
                  <th scope="col">Overlap</th>
                  <th scope="col">Agreement</th>
                  <th scope="col">Shared Top Features</th>
                </tr>
              </thead>
              <tbody>
                {agreementRows.map((row) => (
                  <tr key={row.target}>
                    <td>{row.title ?? targetShortLabel(row.target)}</td>
                    <td className="mono">
                      {row.overlap_count} / {row.top_k}
                    </td>
                    <td className="mono">{formatNumber(row.overlap_pct, 1)}%</td>
                    <td className="mono text-muted">
                      {(row.shared_features ?? []).slice(0, 6).join(", ")}
                      {(row.shared_features?.length ?? 0) > 6 ? "…" : ""}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="models-section" style={{ animationDelay: "140ms" }}>
        <div className="models-section__head">
          <div>
            <h2 className="section-title">Explainability &amp; Model Diagnostics</h2>
            <p className="section-sub">
              {explainCharts.length} static diagnostic figures served from <code>/assets/model/</code> · click any chart to inspect full resolution
            </p>
          </div>
        </div>
        {explainCharts.length === 0 ? (
          <div className="empty-inline">
            No model or explainability charts are available.
          </div>
        ) : (
          <div className="insights-gallery">
            {explainCharts.map((chart, index) => (
              <button
                key={chart.url}
                type="button"
                className="chart-tile"
                onClick={() => openLightbox(explainCharts, index)}
              >
                <div className="chart-tile__media">
                  <img
                    src={chart.url}
                    alt={chart.title}
                    loading="lazy"
                    decoding="async"
                  />
                  <span className="chart-tile__zoom" aria-hidden="true">
                    <ZoomIn size={14} />
                  </span>
                </div>
                <div className="chart-tile__body">
                  <strong>{chart.title}</strong>
                  <span>{chart.caption}</span>
                </div>
              </button>
            ))}
          </div>
        )}
      </section>

      <section className="models-section" style={{ animationDelay: "210ms" }}>
        <div className="models-section__head">
          <div>
            <h2 className="section-title">Exploratory Data Analysis (EDA)</h2>
            <p className="section-sub">
              {filteredEdaCharts.length} of {edaCharts.length} diagnostic figures from the 37,824-hour Lahore dataset
            </p>
          </div>
          {edaCharts.length > 0 && (
            <div
              className="pill-group"
              role="group"
              aria-label="Filter EDA charts"
            >
              {EDA_CATEGORY_LABELS.map((cat) => (
                <button
                  key={cat.id}
                  type="button"
                  className={`pill ${edaCategory === cat.id ? "is-active" : ""}`}
                  aria-pressed={edaCategory === cat.id}
                  onClick={() => setEdaCategory(cat.id)}
                >
                  {cat.label}
                </button>
              ))}
            </div>
          )}
        </div>
        {filteredEdaCharts.length === 0 ? (
          <div className="empty-inline">
            No EDA charts are available for this filter.
          </div>
        ) : (
          <div className="insights-gallery">
            {filteredEdaCharts.map((chart, index) => (
              <button
                key={chart.url}
                type="button"
                className="chart-tile"
                onClick={() => openLightbox(filteredEdaCharts, index)}
              >
                <div className="chart-tile__media">
                  <img
                    src={chart.url}
                    alt={chart.title}
                    loading="lazy"
                    decoding="async"
                  />
                  <span className="chart-tile__zoom" aria-hidden="true">
                    <ZoomIn size={14} />
                  </span>
                </div>
                <div className="chart-tile__body">
                  <strong>{chart.title}</strong>
                  <span>{chart.caption}</span>
                </div>
              </button>
            ))}
          </div>
        )}
      </section>

      {lightbox && (
        <div
          className="lightbox"
          role="dialog"
          aria-modal="true"
          aria-label={lightbox.items[lightbox.index]?.title ?? "Chart preview"}
          onClick={() => setLightbox(null)}
        >
          <div
            className="lightbox__dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="lightbox__head">
              <div>
                <strong>{lightbox.items[lightbox.index]?.title}</strong>
                <span>
                  {lightbox.items[lightbox.index]?.caption} ·{" "}
                  {lightbox.index + 1} / {lightbox.items.length}
                </span>
              </div>
              <button
                type="button"
                className="lightbox__close"
                aria-label="Close chart preview"
                onClick={() => setLightbox(null)}
              >
                <X size={18} aria-hidden="true" />
              </button>
            </div>
            <div className="lightbox__stage">
              {lightbox.items.length > 1 && (
                <button
                  type="button"
                  className="lightbox__nav lightbox__nav--prev"
                  aria-label="Previous chart"
                  onClick={() =>
                    setLightbox((prev) =>
                      prev
                        ? {
                            ...prev,
                            index:
                              (prev.index - 1 + prev.items.length) %
                              prev.items.length,
                          }
                        : null,
                    )
                  }
                >
                  <ChevronLeft size={20} aria-hidden="true" />
                </button>
              )}
              <img
                src={lightbox.items[lightbox.index]?.url}
                alt={lightbox.items[lightbox.index]?.title ?? "Chart"}
              />
              {lightbox.items.length > 1 && (
                <button
                  type="button"
                  className="lightbox__nav lightbox__nav--next"
                  aria-label="Next chart"
                  onClick={() =>
                    setLightbox((prev) =>
                      prev
                        ? {
                            ...prev,
                            index: (prev.index + 1) % prev.items.length,
                          }
                        : null,
                    )
                  }
                >
                  <ChevronRight size={20} aria-hidden="true" />
                </button>
              )}
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
