import { ChevronLeft, ChevronRight, Clock, Layers, MapPin } from "lucide-react";

import type {
  Champion,
  ForecastPayload,
  HealthPayload,
  ModelsPayload,
} from "../api";
import {
  formatGain,
  formatPktDate,
  formatPktDateTime,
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
import { MetricIcon } from "./MetricIcon";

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
    ? `Predicted • Issued ${formatPktDate(issueDate)} ${formatPktTime(issueDate)}`
    : "Predicted • Issue time unavailable";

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

  return (
    <aside className="sidebar" aria-label="Forecast and system status">
      <div className="sidebar__top">
        <div className="brand" aria-label="AgentWeather">
          <span className="brand__mark" aria-hidden="true">
            AW
          </span>
          <span className="brand__text">
            <strong>AgentWeather</strong>
            <span>Lahore forecasting</span>
          </span>
        </div>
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

      <div className="location-card">
        <div>
          <div className="location-card__title">
            <MapPin size={16} strokeWidth={2} aria-hidden="true" />
            Lahore, PK
          </div>
          <p className="location-card__sub">{issueText}</p>
        </div>
        <div className="location-card__meta">
          <span>
            <Clock size={13} aria-hidden="true" />
            24h
          </span>
          <span>
            <Layers size={13} aria-hidden="true" />
            6 KPIs
          </span>
        </div>
      </div>

      <section className="hero-card" aria-label="Focused forecast metric">
        <div className="hero-card__top">
          <button
            type="button"
            className="hero-arrow"
            onClick={() => onCycleMetric(-1)}
            aria-label="Previous forecast metric"
          >
            <ChevronLeft size={18} aria-hidden="true" />
          </button>
          <span className="hero-card__label">
            {metricDefinition.label} forecast
          </span>
          <button
            type="button"
            className="hero-arrow"
            onClick={() => onCycleMetric(1)}
            aria-label="Next forecast metric"
          >
            <ChevronRight size={18} aria-hidden="true" />
          </button>
        </div>
        <div className="hero-card__value" aria-live="polite">
          {formatHeroValue(selectedMetric, latestValue)}
        </div>
        <div className="hero-card__unit">
          {metricUnit(selectedMetric, tempUnit)}
        </div>
        <div className="hero-card__pill">
          <MetricIcon metric={selectedMetric} size={14} />
          <span>{summary}</span>
        </div>
      </section>

      <div className="sidebar__status">
        <section className="status-card" aria-label="Engine status">
          <div className="status-card__row">
            <span className="status-card__label">Engine status</span>
            <span className={`chip chip--${engineTone}`}>
              {ENGINE_BADGE[engine]}
            </span>
          </div>
          <div className="status-card__metric">
            <span>{engineTitle}</span>
            <span className="mono">
              {engine === "offline" || engine === "waking" || latencyMs === null
                ? "—"
                : `${Math.round(latencyMs)} ms`}
            </span>
          </div>
          <span className="status-card__hint">{backendText}</span>
          <span className="status-card__hint">{feedText}</span>
        </section>

        <section className="status-card" aria-label="Training and pipeline status">
          <div className="status-card__row">
            <span className="status-card__label">Training / pipeline</span>
            <span className={`chip chip--${jobTone}`}>{jobBadge}</span>
          </div>
          <div className="status-card__metric">
            <span>{jobPrimary}</span>
          </div>
          <span className="status-card__hint" title={jobHint}>
            {jobHint}
          </span>
        </section>

        <section
          className="status-card status-card--dark"
          aria-label="Active champion model"
        >
          <div className="status-card__row">
            <span className="status-card__label">Active champion</span>
            {championFamily && (
              <span className="chip chip--on-dark">
                {familyLabel(championFamily)}
              </span>
            )}
          </div>
          <strong className="status-card__champion">{championName}</strong>
          <div className="status-card__row status-card__row--end">
            <span className="status-card__hint status-card__hint--on-dark">
              {gainLabel}
            </span>
            <span className="mono status-card__gain">{formatGain(gainValue)}</span>
          </div>
        </section>
      </div>

      <div className="skyline" aria-hidden="true">
        <svg viewBox="0 0 320 138" preserveAspectRatio="xMidYMax meet">
          <circle cx="222" cy="78" r="35" fill="#cbd5e1" opacity="0.55" />
          <path
            d="M0 138V108h22V82h18v26h20V68h26v40h18V92h26v16h20V58h22v32h24V76h24v62Z"
            fill="#cbd5e1"
            opacity="0.65"
          />
          <path
            d="M0 138v-24h38V88h22v26h24V70h34v34h24v-22h26v22h30V52h28v52h26v-18h32v52Z"
            fill="#94a3b8"
          />
          <g fill="#f8fafc" opacity="0.85">
            <rect x="46" y="96" width="5" height="7" rx="1" />
            <rect x="55" y="96" width="5" height="7" rx="1" />
            <rect x="94" y="78" width="5" height="7" rx="1" />
            <rect x="103" y="78" width="5" height="7" rx="1" />
            <rect x="94" y="90" width="5" height="7" rx="1" />
            <rect x="103" y="90" width="5" height="7" rx="1" />
            <rect x="194" y="62" width="5" height="7" rx="1" />
            <rect x="203" y="62" width="5" height="7" rx="1" />
            <rect x="194" y="75" width="5" height="7" rx="1" />
            <rect x="203" y="75" width="5" height="7" rx="1" />
            <rect x="252" y="88" width="5" height="7" rx="1" />
            <rect x="261" y="88" width="5" height="7" rx="1" />
            <rect x="252" y="101" width="5" height="7" rx="1" />
            <rect x="261" y="101" width="5" height="7" rx="1" />
          </g>
          <path
            d="M0 138v-14h44v-9h34v10h44v-13h38v14h40v-9h42v9h38v13Z"
            fill="#475569"
          />
        </svg>
      </div>
    </aside>
  );
}
