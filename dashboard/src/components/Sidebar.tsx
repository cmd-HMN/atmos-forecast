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
  zoneLabel,
} from "../lib/format";
import type { LocationOption } from "../lib/location";
import {
  familyLabel,
  formatHeroValue,
  heroSummary,
  METRICS,
  metricUnit,
  metricValue,
  metricValues,
  staticMetricUnit,
  unitOptions,
  type MetricId,
  type UnitKey,
  type UnitSettings,
  type UnitValue,
} from "../lib/metrics";
import type { EngineStatus } from "../types";
import { LocationPicker } from "./LocationPicker";
import { Skyline } from "./Skyline";

interface SidebarProps {
  engine: EngineStatus;
  latencyMs: number | null;
  ageText: string;
  health: HealthPayload | null;
  forecast: ForecastPayload | null;
  models: ModelsPayload | null;
  selectedMetric: MetricId;
  onCycleMetric: (direction: -1 | 1) => void;
  units: UnitSettings;
  onUnitChange: (key: UnitKey, value: UnitValue) => void;
  location: LocationOption;
  onSelectLocation: (location: LocationOption) => void;
  timeZone: string;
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
  units,
  onUnitChange,
  location,
  onSelectLocation,
  timeZone,
}: SidebarProps) {
  const hourly = (forecast?.hourly ?? []).filter(
    (point) => Object.keys(point.predictions ?? {}).length > 0,
  );
  const latestPoint = hourly[hourly.length - 1] ?? forecast?.latest ?? null;
  const values = metricValues(hourly, selectedMetric, units);
  const latestValue =
    values.length > 0
      ? values[values.length - 1]
      : latestPoint
        ? metricValue(latestPoint.predictions, selectedMetric, units)
        : Number.NaN;
  const summary = latestPoint
    ? heroSummary(selectedMetric, values, units, latestPoint.predictions)
    : "Waiting for forecast";

  const metricDefinition = METRICS[selectedMetric];
  const unitChoices = unitOptions(selectedMetric);
  const issueDate = parseUtc(latestPoint?.issue_time_utc ?? null);
  const isLiveForecast = forecast?.family === "open-meteo-live";
  const issueText = issueDate
    ? `${isLiveForecast ? "Live forecast" : "Predicted"} • ${isLiveForecast ? "Updated" : "Issued"} ${formatPktTime(issueDate, timeZone)}`
    : "Predicted • Issue time unavailable";
  const extremeZone = zoneLabel(issueDate ?? new Date(), timeZone);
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
          timeZone,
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
  const hasChampion = Boolean(
    champion?.registry_key ||
      forecast?.champion?.registry_key ||
      models?.active_champion ||
      health?.champion,
  );
  const hasGain = typeof gainValue === "number" && Number.isFinite(gainValue);
  const championTone: "ok" | "warn" | "error" = !hasChampion
    ? "error"
    : hasValGain && hasGain
      ? "ok"
      : "warn";
  const championHint = !hasChampion
    ? "No champion manifest reported"
    : `${gainLabel} ${formatGain(gainValue)}`;
  const jobDotTone: "ok" | "warn" | "error" = jobRunning
    ? "ok"
    : jobError
      ? "error"
      : jobOk
        ? "ok"
        : "warn";

  const [pinnedStatus, setPinnedStatus] = useState<
    "engine" | "training" | "champion" | null
  >(null);
  const [hoveredStatus, setHoveredStatus] = useState<
    "engine" | "training" | "champion" | null
  >(null);
  const statusOpen = (
    key: "engine" | "training" | "champion",
  ): boolean => pinnedStatus === key;
  const statusHovered = (
    key: "engine" | "training" | "champion",
  ): boolean => hoveredStatus === key && pinnedStatus !== key;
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
        <LocationPicker location={location} onSelect={onSelectLocation} />
        {unitChoices.length > 0 ? (
          <div
            className="unit-toggle"
            role="group"
            aria-label={`${metricDefinition.label} unit`}
          >
            {unitChoices.map((option) => (
              <button
                key={option.label}
                type="button"
                aria-pressed={units[option.key] === option.value}
                onClick={() => onUnitChange(option.key, option.value)}
              >
                {option.label}
              </button>
            ))}
          </div>
        ) : (
          <div
            className="unit-toggle unit-toggle--static"
            aria-label={`${metricDefinition.label} unit`}
          >
            <span>
              {selectedMetric === "uv"
                ? "Index"
                : staticMetricUnit(selectedMetric)}
            </span>
          </div>
        )}
      </div>

      <article className="weather-card" aria-label="Focused forecast metric">
        <div className="weather-card__head">
          <div className="weather-card__place">
            <div className="weather-card__city">
              <MapPin size={16} strokeWidth={2.25} aria-hidden="true" />
              <span>
                {location.name}
                {location.countryCode ? `, ${location.countryCode}` : ""}
              </span>
            </div>
            <p className="weather-card__issued">{issueText}</p>
          </div>
          {high && low && (
            <div
              className="weather-card__extremes"
              key={`extremes-${selectedMetric}`}
              aria-label={`24-hour ${metricDefinition.label} high and low`}
            >
              <span title={`High at ${extremeTime(high)} ${extremeZone}`}>
                <ArrowUp size={12} aria-hidden="true" />
                {extremeText(high)}
              </span>
              <span title={`Low at ${extremeTime(low)} ${extremeZone}`}>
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
            {metricUnit(selectedMetric, units)}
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
          {statusHovered("engine") && (
            <div className="status-card__hintbox" role="tooltip">
              <span className={`status-dot status-dot--${engineTone}`} />
              <div className="status-card__hintcontent">
                <strong>{engineTitle}</strong>
                <span>
                  {engine === "offline" ||
                  engine === "waking" ||
                  latencyMs === null
                    ? backendText
                    : `${backendText} · ${Math.round(latencyMs)} ms`}
                </span>
              </div>
            </div>
          )}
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
          {statusHovered("training") && (
            <div className="status-card__hintbox" role="tooltip">
              <span className={`status-dot status-dot--${jobDotTone}`} />
              <div className="status-card__hintcontent">
                <strong>{jobBadge}</strong>
                <span>{jobHint}</span>
              </div>
            </div>
          )}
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
          {statusHovered("champion") && (
            <div className="status-card__hintbox" role="tooltip">
              <span className={`status-dot status-dot--${championTone}`} />
              <div className="status-card__hintcontent">
                <strong>{championName}</strong>
                <span>{championHint}</span>
              </div>
            </div>
          )}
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

      <Skyline />
    </aside>
  );
}
