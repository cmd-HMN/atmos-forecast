import { RefreshCw } from "lucide-react";

import type {
  ForecastPayload,
  ForecastPoint,
  ModelFamily,
} from "../api";
import {
  formatPktDate,
  formatPktTime,
  formatUtcTime,
  parseUtc,
  zoneLabel,
} from "../lib/format";
import {
  familyLabel,
  formatMetricValue,
  METRIC_IDS,
  metricValue,
  rainChancePercent,
  type MetricId,
  type UnitSettings,
} from "../lib/metrics";
import { ForecastChart } from "./ForecastChart";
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
      <article className="card chart-card">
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
      </article>

      <article className="card table-card">
        <div className="card-head">
          <div>
            <h2 className="section-title">Hourly Forecast Table (PKT &amp; UTC)</h2>
            <p className="section-sub">
              {live
                ? `Live forecast · Open-Meteo · not from the Lahore-trained model · ${hourly.length} hour(s)`
                : `Predicted values · not observed · ${hourly.length} hour(s) · ${familyLabel(forecast.family)} family`}
            </p>
          </div>
          <span className="chip chip--neutral">Predicted</span>
        </div>

        {hasRows ? (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">
                    Time ({live ? zoneLabel(new Date(), timeZone) : "PKT"})
                  </th>
                  <th scope="col">Time (UTC)</th>
                  <th scope="col">AQI</th>
                  <th scope="col">Temp</th>
                  <th scope="col">Humidity</th>
                  <th scope="col">UV</th>
                  <th scope="col">Wind</th>
                  <th scope="col">Rain</th>
                  <th scope="col">Rain chance</th>
                </tr>
              </thead>
              <tbody>
                {hourly.map((point, index) => {
                  const date = parseUtc(point.forecast_time_utc);
                  return (
                    <tr key={`${point.forecast_time_utc ?? "row"}-${index}`}>
                      <td className="mono">
                        {date
                          ? `${formatPktDate(date, false, timeZone)} ${formatPktTime(date, timeZone)}`
                          : "—"}
                      </td>
                      <td className="mono text-muted">
                        {formatUtcTime(date)}
                      </td>
                      {METRIC_IDS.map((metric) => (
                        <td key={metric} className="mono">
                          {formatMetricValue(
                            metric,
                            metricValue(point.predictions, metric, units),
                            units,
                            true,
                          )}
                        </td>
                      ))}
                      <td className="mono">
                        {Math.round(rainChancePercent(point.predictions))}%
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="empty-inline">No forecast rows to tabulate.</div>
        )}
      </article>
    </div>
  );
}
