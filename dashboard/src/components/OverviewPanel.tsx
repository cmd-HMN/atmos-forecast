import { RefreshCw } from "lucide-react";

import type {
  ForecastPayload,
  ForecastPoint,
  ModelFamily,
} from "../api";
import {
  familyLabel,
  METRIC_IDS,
  type MetricId,
  type UnitSettings,
} from "../lib/metrics";
import { ForecastChart } from "./ForecastChart";
import { HourlyForecastStrip } from "./HourlyForecastStrip";
import { MetricCard } from "./MetricCard";

interface OverviewPanelProps {
  forecast: ForecastPayload | null;
  family: ModelFamily;
  onFamilyChange: (family: ModelFamily) => void;
  familyLoading: boolean;
  familyError: string | null;
  selectedMetric: MetricId;
  onSelectMetric: (metric: MetricId) => void;
  units: UnitSettings;
  loading: boolean;
  live?: boolean;
  timeZone?: string;
  forecastError?: string | null;
  actualHourly?: ForecastPoint[];
  currentPoint?: ForecastPoint | null;
  historicalHourly?: ForecastPoint[];
}

const FAMILIES: ModelFamily[] = ["auto", "baseline", "statistical", "deep"];

export function OverviewPanel({
  forecast,
  family,
  onFamilyChange,
  familyLoading,
  familyError,
  selectedMetric,
  onSelectMetric,
  units,
  loading,
  live = false,
  timeZone,
  forecastError,
  actualHourly,
  currentPoint,
  historicalHourly,
}: OverviewPanelProps) {
  const hourly = (forecast?.hourly ?? []).filter(
    (point) => Object.keys(point.predictions ?? {}).length > 0,
  );
  const hasRows = hourly.length > 0;

  if (loading && !forecast) {
    return (
      <div className="panel-stack">
        <div className="state-card state-card--loading">
          <RefreshCw size={20} className="spin" aria-hidden="true" />
          <div>
            <strong>{live ? "Loading live forecast" : "Loading forecast"}</strong>
            <p>
              {live
                ? "Requesting live Open-Meteo weather and air-quality data for this location."
                : "Requesting the latest ledger forecast and alert feed."}
            </p>
          </div>
        </div>
      </div>
    );
  }

  if (!forecast) {
    return (
      <div className="panel-stack">
        <div className="state-card">
          <strong>
            {live ? "Live forecast unavailable" : "Forecast endpoint unavailable"}
          </strong>
          <p>
            {live
              ? (forecastError ??
                "The live Open-Meteo forecast could not be loaded for this location.")
              : "The dashboard could not load /api/forecast. The rest of the workspace will show data for whatever endpoints responded."}
          </p>
        </div>
      </div>
    );
  }

  return (
    <div className="panel-stack">
      <section className="chart-card">
        <div className="chart-card__toolbar">
          {live ? (
            <span className="chip chip--neutral">Live Open-Meteo forecast</span>
          ) : (
            <div className="pill-group" role="group" aria-label="Model family">
              {FAMILIES.map((option) => (
                <button
                  key={option}
                  type="button"
                  className={`pill ${family === option ? "is-active" : ""}`}
                  aria-pressed={family === option}
                  onClick={() => onFamilyChange(option)}
                  disabled={familyLoading}
                >
                  {familyLabel(option)}
                </button>
              ))}
            </div>
          )}
          {!live && familyLoading && (
            <span className="inline-note">
              <RefreshCw size={13} className="spin" aria-hidden="true" />
              Loading {familyLabel(family)} forecast…
            </span>
          )}
        </div>

        {!live && familyError && (
          <div className="inline-error" role="status">
            {familyLabel(family)} forecast unavailable: {familyError}
          </div>
        )}

        {!hasRows ? (
          <div className="state-card state-card--compact">
            <strong>No hourly forecast rows</strong>
            <p>
              /api/forecast returned {forecast.count} row(s) for family{" "}
              {forecast.family}. Forecast metrics cannot be displayed until the
              pipeline writes a new forecast.
            </p>
          </div>
        ) : (
          <>
            <ForecastChart
              hourly={hourly}
              metric={selectedMetric}
              units={units}
              modelKey={
                forecast.champion?.registry_key ??
                hourly[hourly.length - 1]?.model_key ??
                null
              }
              family={forecast.family}
              timeZone={timeZone}
              live={live}
              actualHourly={actualHourly}
              currentPoint={currentPoint}
            />

            <div className="details-head">
              <h2 className="section-title">More details of the next 24 hours</h2>
              <span className="section-sub">
                Select a card to focus its series on the chart
              </span>
            </div>
            <div className="metric-grid">
              {METRIC_IDS.map((metric) => (
                <MetricCard
                  key={metric}
                  metric={metric}
                  hourly={hourly}
                  units={units}
                  selected={selectedMetric === metric}
                  onSelect={onSelectMetric}
                  timeZone={timeZone}
                />
              ))}
            </div>
          </>
        )}
      </section>

      <HourlyForecastStrip
        hourly={hourly}
        actualHourly={actualHourly}
        currentPoint={currentPoint}
        historicalHourly={historicalHourly}
        units={units}
        selectedMetric={selectedMetric}
        timeZone={timeZone}
      />
    </div>
  );
}
