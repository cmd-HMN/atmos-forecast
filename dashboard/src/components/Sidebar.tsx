import {
  ArrowDown,
  ArrowUp,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  MapPin,
} from "lucide-react";
import { useState } from "react";

import type {
  Champion,
  ForecastPayload,
  HealthPayload,
  ModelsPayload,
} from "../api";
import {
  formatGain,
  formatPktDateTime,
  formatPktHour,
  formatPktTime,
  parseUtc,
} from "../lib/format";
import {
  familyLabel,
  formatHeroValue,
  heroSummary,
  METRICS,
  metricUnit,
  metricValue,
  metricValues,
  type MetricId,
  type TempUnit,
} from "../lib/metrics";
import type { EngineStatus } from "../types";

interface SidebarProps {
  engine: EngineStatus;
  latencyMs: number | null;
  ageText: string;
  health: HealthPayload | null;
  forecast: ForecastPayload | null;
  models: ModelsPayload | null;
  selectedMetric: MetricId;
  onCycleMetric: (direction: -1 | 1) => void;
  tempUnit: TempUnit;
  onTempUnitChange: (unit: TempUnit) => void;
}

const ENGINE_BADGE: Record<EngineStatus, string> = {
  waking: "CONNECTING",
  live: "200 OK",
  stale: "200 OK",
  empty: "200 OK",
  offline: "OFFLINE",
};

function activeChampion(
  models: ModelsPayload | null,
  forecast: ForecastPayload | null,
  health: HealthPayload | null,
): Champion | null {
  if (forecast?.champion) return forecast.champion;
  if (models) {
    const direct = models.families[models.active_family]?.champion;
    if (direct) return direct;
    const target = models.active_champion ?? health?.champion;
    for (const family of Object.values(models.families)) {
      if (family.champion?.registry_key === target) return family.champion;
    }
  }
  return null;
}

export function Sidebar({
  engine,
  latencyMs,
  ageText,
  health,
  forecast,
  models,
  selectedMetric,
  onCycleMetric,
  tempUnit,
  onTempUnitChange,
}: SidebarProps) {
  const hourly = (forecast?.hourly ?? []).filter(
    (point) => Object.keys(point.predictions ?? {}).length > 0,
  );
  const latestPoint = hourly[hourly.length - 1] ?? forecast?.latest ?? null;
  const values = metricValues(hourly, selectedMetric, tempUnit);
  const latestValue =
    values.length > 0
      ? values[values.length - 1]
      : latestPoint
        ? metricValue(latestPoint.predictions, selectedMetric, tempUnit)
        : Number.NaN;
  const summary = latestPoint
    ? heroSummary(selectedMetric, values, tempUnit, latestPoint.predictions)
    : "Waiting for forecast";

  const metricDefinition = METRICS[selectedMetric];
  const issueDate = parseUtc(latestPoint?.issue_time_utc ?? null);
  const issueText = issueDate
    ? `Predicted • Issued ${formatPktTime(issueDate)}`
    : "Predicted • Issue time unavailable";
  const extremes = hourly
    .map((point, index) => ({
      point,
      value: values[index],
    }))
    .filter((item) => Number.isFinite(item.value));
  const high =
    extremes.length > 0
      ? extremes.reduce((best, item) => (item.value > best.value ? item : best))
      : null;
  const low =
    extremes.length > 0
      ? extremes.reduce((best, item) => (item.value < best.value ? item : best))
      : null;
  const extremeTime = (item: typeof high) =>
    item
      ? formatPktHour(
          parseUtc(item.point.forecast_time_utc ?? item.point.issue_time_utc),
        )
      : "—";
  const extremeText = (item: typeof high) =>
    item
      ? `${formatHeroValue(selectedMetric, item.value)} · ${extremeTime(item)}`
      : "—";

  const engineTone =
    engine === "live"
      ? "ok"
      : engine === "offline"
        ? "error"
        : engine === "waking"
          ? "neutral"
          : "warn";
  const engineTitle =
    engine === "live"
      ? "Engine live"
      : engine === "stale"
        ? "API live · forecast stale"
        : engine === "empty"
          ? "API live · no forecast rows"
          : engine === "offline"
            ? "Engine offline"
            : "Connecting";
  const backendText =
    engine === "offline"
      ? "ML backend unreachable"
      : engine === "waking"
        ? "Checking ML backend"
        : "ML backend online";
  const feedText =
    engine === "live"
      ? "Forecast feed available"
      : engine === "stale"
        ? `Forecast stale · ${ageText}`
        : engine === "empty"
          ? "Forecast feed returned 0 rows"
          : engine === "offline"
            ? "No backend response"
            : "Loading forecast feed";

  const job = health?.job;
  const jobRunning = Boolean(job?.running);
  const jobError = job?.last_status === "error";
  const jobOk = job?.last_status === "ok";
  const jobBadge = jobRunning
    ? "Running"
    : jobError
      ? "Error"
      : jobOk
        ? "Success"
        : "Idle";
  const jobTone = jobRunning
    ? "neutral"
    : jobError
      ? "error"
      : jobOk
        ? "ok"
        : "neutral";
  const jobPrimary = jobRunning
    ? `Running: ${job?.current_job ?? "pipeline"}`
    : job?.last_job
      ? `Last job: ${job.last_job}`
      : "No run recorded";
  const lastRunDate = parseUtc(job?.last_run_utc ?? null);
  const jobHint = jobError
    ? (job?.last_error ?? "Last pipeline run failed.")
    : lastRunDate
      ? `Last run ${formatPktDateTime(lastRunDate)}`
      : "In-memory status resets on restart";

  const champion = activeChampion(models, forecast, health);
  const championName =
    champion?.registry_key ??
    forecast?.champion?.registry_key ??
    models?.active_champion ??
    health?.champion ??
    "No champion manifest";
  const championFamily =
    champion?.family ?? forecast?.family ?? models?.active_family ?? null;
  const hasValGain = typeof champion?.val_rmse_gain_pct === "number";
  const gainValue = hasValGain
    ? champion?.val_rmse_gain_pct
    : (champion?.mean_rmse_gain_pct ?? health?.champion_gain_pct ?? null);
  const gainLabel = hasValGain ? "Val gain" : "Test gain";

  const [pinnedStatus, setPinnedStatus] = useState<
    "engine" | "training" | "champion" | null
  >(null);
  const [hoveredStatus, setHoveredStatus] = useState<
    "engine" | "training" | "champion" | null
  >(null);
  const statusOpen = (
    key: "engine" | "training" | "champion",
  ): boolean => pinnedStatus === key || hoveredStatus === key;
  const statusHandlers = (key: "engine" | "training" | "champion") => ({
    onMouseEnter: () => setHoveredStatus(key),
    onMouseLeave: () =>
      setHoveredStatus((current) => (current === key ? null : current)),
  });
  const toggleStatus = (key: "engine" | "training" | "champion") =>
    setPinnedStatus((current) => (current === key ? null : key));

  return (
    <aside className="sidebar" aria-label="Forecast and system status">
      <div className="sidebar__scroll">
      <div className="sidebar__top">
        <div className="unit-toggle" role="group" aria-label="Temperature unit">
          <button
            type="button"
            aria-pressed={tempUnit === "C"}
            onClick={() => onTempUnitChange("C")}
          >
            °C
          </button>
          <button
            type="button"
            aria-pressed={tempUnit === "F"}
            onClick={() => onTempUnitChange("F")}
          >
            °F
          </button>
        </div>
      </div>

      <article className="weather-card" aria-label="Focused forecast metric">
        <div className="weather-card__head">
          <div className="weather-card__place">
            <div className="weather-card__city">
              <MapPin size={16} strokeWidth={2.25} aria-hidden="true" />
              <span>Lahore, PK</span>
            </div>
            <p className="weather-card__issued">{issueText}</p>
          </div>
          {high && low && (
            <div
              className="weather-card__extremes"
              key={`extremes-${selectedMetric}`}
              aria-label={`24-hour ${metricDefinition.label} high and low`}
            >
              <span title={`High at ${extremeTime(high)} PKT`}>
                <ArrowUp size={12} aria-hidden="true" />
                {extremeText(high)}
              </span>
              <span title={`Low at ${extremeTime(low)} PKT`}>
                <ArrowDown size={12} aria-hidden="true" />
                {extremeText(low)}
              </span>
            </div>
          )}
        </div>

        <div
          className="weather-card__metric"
          key={`metric-${selectedMetric}-${latestValue}`}
        >
          <div className="weather-card__value-row">
            <button
              type="button"
              className="weather-arrow"
              onClick={() => onCycleMetric(-1)}
              aria-label="Previous forecast metric"
            >
              <ChevronLeft size={16} aria-hidden="true" />
            </button>
            <div className="weather-card__value" aria-live="polite">
              {formatHeroValue(selectedMetric, latestValue)}
            </div>
            <button
              type="button"
              className="weather-arrow"
              onClick={() => onCycleMetric(1)}
              aria-label="Next forecast metric"
            >
              <ChevronRight size={16} aria-hidden="true" />
            </button>
          </div>
          <div className="weather-card__unit">
            {metricUnit(selectedMetric, tempUnit)}
          </div>
          <div className="weather-card__summary">
            {summary.replace(" · ", " • ")}
          </div>
        </div>
      </article>

      <div className="sidebar__status">
        <section
          className={`status-card${statusOpen("engine") ? " status-card--open" : ""}`}
          aria-label="Engine status"
          {...statusHandlers("engine")}
        >
          <button
            type="button"
            className="status-card__toggle"
            aria-expanded={statusOpen("engine")}
            onClick={() => toggleStatus("engine")}
          >
            <span className="status-card__label">Engine status</span>
            <ChevronDown
              className="status-card__chevron"
              size={14}
              aria-hidden="true"
            />
          </button>
          <div className="status-card__body">
            <div className="status-card__inner">
              <div className="status-card__metric">
                <span>{engineTitle}</span>
                <span
                  className={`status-card__badge status-card__badge--${engineTone}`}
                >
                  {ENGINE_BADGE[engine]}
                </span>
              </div>
              <span className="status-card__hint">
                {engine === "offline" ||
                engine === "waking" ||
                latencyMs === null
                  ? "Response time unavailable"
                  : `Response time ${Math.round(latencyMs)} ms`}
              </span>
              <span className="status-card__hint">{backendText}</span>
              <span className="status-card__hint">{feedText}</span>
            </div>
          </div>
        </section>

        <section
          className={`status-card${statusOpen("training") ? " status-card--open" : ""}`}
          aria-label="Training and pipeline status"
          {...statusHandlers("training")}
        >
          <button
            type="button"
            className="status-card__toggle"
            aria-expanded={statusOpen("training")}
            onClick={() => toggleStatus("training")}
          >
            <span className="status-card__label">Training / pipeline</span>
            <ChevronDown
              className="status-card__chevron"
              size={14}
              aria-hidden="true"
            />
          </button>
          <div className="status-card__body">
            <div className="status-card__inner">
              <div className="status-card__metric">
                <span>{jobPrimary}</span>
                <span
                  className={`status-card__badge status-card__badge--${jobTone}`}
                >
                  {jobBadge}
                </span>
              </div>
              <span className="status-card__hint" title={jobHint}>
                {jobHint}
              </span>
            </div>
          </div>
        </section>

        <section
          className={`status-card${statusOpen("champion") ? " status-card--open" : ""}`}
          aria-label="Active champion model"
          {...statusHandlers("champion")}
        >
          <button
            type="button"
            className="status-card__toggle"
            aria-expanded={statusOpen("champion")}
            onClick={() => toggleStatus("champion")}
          >
            <span className="status-card__label">Active champion</span>
            <ChevronDown
              className="status-card__chevron"
              size={14}
              aria-hidden="true"
            />
          </button>
          <div className="status-card__body">
            <div className="status-card__inner">
              <div className="status-card__row">
                <strong className="status-card__champion">{championName}</strong>
                {championFamily && (
                  <span className="status-card__badge status-card__badge--neutral">
                    {familyLabel(championFamily)}
                  </span>
                )}
              </div>
              <div className="status-card__row status-card__row--end">
                <span className="status-card__hint">{gainLabel}</span>
                <span className="mono status-card__gain">
                  {formatGain(gainValue)}
                </span>
              </div>
            </div>
          </div>
        </section>
      </div>
      </div>

      <div className="skyline" aria-hidden="true">
        <svg viewBox="0 0 320 300" preserveAspectRatio="xMidYMax meet">
          <defs>
            <pattern
              id="aw-sky-windows"
              width="7"
              height="9"
              patternUnits="userSpaceOnUse"
            >
              <rect
                x="1.5"
                y="1.5"
                width="3.5"
                height="5.5"
                fill="#1e293b"
                opacity="0.5"
              />
            </pattern>
            <pattern
              id="aw-sky-stripes"
              width="8"
              height="7"
              patternUnits="userSpaceOnUse"
            >
              <rect
                x="0"
                y="1.5"
                width="8"
                height="3"
                fill="#334155"
                opacity="0.45"
              />
            </pattern>
            <pattern
              id="aw-sky-bars"
              width="6"
              height="10"
              patternUnits="userSpaceOnUse"
            >
              <rect
                x="0"
                y="2"
                width="6"
                height="2"
                fill="#cbd5e1"
                opacity="0.35"
              />
            </pattern>
          </defs>

          <g transform="translate(-40 0) scale(1.55)">
          <circle cx="190" cy="78" r="40" fill="#cbd5e1" opacity="0.28" />

          {/* back skyline */}
          <rect x="0" y="128" width="44" height="62" fill="#334155" />
          <rect x="26" y="98" width="22" height="92" fill="#475569" />
          <rect x="26" y="98" width="22" height="92" fill="url(#aw-sky-bars)" />
          <rect x="206" y="116" width="26" height="74" fill="#475569" />
          <rect x="206" y="116" width="26" height="74" fill="url(#aw-sky-bars)" />
          <rect x="230" y="132" width="34" height="58" fill="#334155" />
          <rect x="230" y="132" width="34" height="58" fill="url(#aw-sky-windows)" />

          {/* tall art-deco tower */}
          <rect x="72" y="0" width="3" height="32" fill="#94a3b8" />
          <rect x="68" y="30" width="12" height="12" fill="#94a3b8" />
          <rect x="63" y="42" width="22" height="14" fill="#94a3b8" />
          <polygon points="57,56 85,56 91,72 57,72" fill="#94a3b8" />
          <polygon points="74,56 85,56 91,72 74,72" fill="#64748b" />
          <rect x="50" y="72" width="27" height="110" fill="#94a3b8" />
          <rect x="77" y="72" width="24" height="110" fill="#64748b" />
          <rect x="56" y="76" width="3" height="98" fill="#1e293b" opacity="0.4" />
          <rect x="63" y="76" width="3" height="98" fill="#1e293b" opacity="0.4" />
          <rect x="70" y="76" width="3" height="98" fill="#1e293b" opacity="0.4" />
          <rect x="77" y="72" width="2" height="110" fill="#94a3b8" />
          <rect x="84" y="76" width="3" height="98" fill="#1e293b" opacity="0.45" />
          <rect x="91" y="76" width="3" height="98" fill="#1e293b" opacity="0.45" />
          <rect x="67" y="46" width="14" height="2" fill="#475569" opacity="0.7" />
          <rect x="62" y="60" width="24" height="2" fill="#475569" opacity="0.5" />

          {/* mid-rise with sloped roof and banded windows */}
          <polygon points="101,120 118,108 160,108 160,120" fill="#cbd5e1" opacity="0.6" />
          <rect x="101" y="120" width="59" height="62" fill="#cbd5e1" opacity="0.82" />
          <rect x="101" y="120" width="59" height="62" fill="url(#aw-sky-stripes)" />
          <rect x="101" y="120" width="11" height="62" fill="#64748b" />
          <rect x="126" y="108" width="3" height="12" fill="#64748b" />
          <rect x="142" y="108" width="3" height="12" fill="#64748b" />
          <rect x="160" y="96" width="18" height="86" fill="#64748b" />
          <rect x="160" y="96" width="18" height="86" fill="url(#aw-sky-bars)" />

          {/* right blocks */}
          <polygon points="180,96 192,84 208,84 208,96" fill="#94a3b8" />
          <rect x="180" y="96" width="28" height="86" fill="#94a3b8" />
          <rect x="180" y="96" width="28" height="86" fill="url(#aw-sky-windows)" />
          <rect x="208" y="140" width="26" height="42" fill="#64748b" />
          <rect x="208" y="140" width="26" height="42" fill="url(#aw-sky-windows)" />
          <rect x="234" y="158" width="32" height="24" fill="#475569" />
          <rect x="234" y="158" width="32" height="24" fill="url(#aw-sky-bars)" />

          {/* foreground base */}
          <rect x="0" y="156" width="58" height="34" fill="#475569" />
          <rect x="0" y="156" width="58" height="34" fill="url(#aw-sky-windows)" />
          <rect x="58" y="174" width="88" height="16" fill="#1e293b" opacity="0.45" />
          <rect x="252" y="160" width="68" height="30" fill="#334155" />
          <rect x="252" y="160" width="68" height="30" fill="url(#aw-sky-bars)" />
          <rect x="0" y="184" width="320" height="6" fill="#0f172a" opacity="0.55" />
          </g>
        </svg>
      </div>
    </aside>
  );
}
