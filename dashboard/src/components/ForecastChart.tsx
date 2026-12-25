import { useId } from "react";

import type { ForecastPoint } from "../api";
import {
  formatPktHour,
  formatPktTime,
  parseUtc,
} from "../lib/format";
import {
  familyLabel,
  formatMetricValue,
  METRICS,
  metricUnit,
  metricValues,
  peakPoint,
  type MetricId,
  type UnitSettings,
} from "../lib/metrics";

interface ForecastChartProps {
  hourly: ForecastPoint[];
  metric: MetricId;
  units: UnitSettings;
  modelKey: string | null;
  family: string;
  timeZone?: string;
  live?: boolean;
}

const WIDTH = 720;
const HEIGHT = 230;
const PAD = { top: 20, right: 18, bottom: 34, left: 52 };
const INNER_W = WIDTH - PAD.left - PAD.right;
const INNER_H = HEIGHT - PAD.top - PAD.bottom;

function tickIndexes(count: number): number[] {
  if (count <= 1) return count === 1 ? [0] : [];
  const ticks = Math.min(7, count);
  const indexes = new Set<number>();
  for (let i = 0; i < ticks; i += 1) {
    indexes.add(Math.round((i * (count - 1)) / (ticks - 1)));
  }
  return [...indexes];
}

export function ForecastChart({
  hourly,
  metric,
  units,
  modelKey,
  family,
  timeZone,
  live = false,
}: ForecastChartProps) {
  const gradientId = useId().replace(/:/g, "");
  const values = metricValues(hourly, metric, units);
  const definition = METRICS[metric];

  if (hourly.length === 0 || values.length === 0) {
    return (
      <div className="chart-empty" role="status">
        No forecast rows are available for this family yet.
      </div>
    );
  }

  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const spread = maxValue - minValue;
  const padding = spread === 0 ? Math.max(1, Math.abs(maxValue) * 0.1) : spread * 0.12;
  const low = minValue - padding;
  const high = maxValue + padding;
  const xOf = (index: number) =>
    hourly.length === 1
      ? PAD.left + INNER_W / 2
      : PAD.left + (index / (hourly.length - 1)) * INNER_W;
  const yOf = (value: number) =>
    PAD.top + (1 - (value - low) / (high - low)) * INNER_H;
  const points = values.map((value, index) => ({
    x: xOf(index),
    y: yOf(value),
  }));
  const line = points.map((point) => `${point.x.toFixed(1)},${point.y.toFixed(1)}`).join(" ");
  const area = `${PAD.left},${PAD.top + INNER_H} ${line} ${PAD.left + INNER_W},${PAD.top + INNER_H}`;
  const peak = peakPoint(hourly, metric, units);
  const peakTime = formatPktTime(
    parseUtc(peak.point?.forecast_time_utc ?? null),
    timeZone,
  );
  const latestPoint = hourly[hourly.length - 1];
  const latestDate = parseUtc(latestPoint?.forecast_time_utc ?? null);
  const gridFractions = [0, 0.25, 0.5, 0.75, 1];

  return (
    <div className="chart-wrap">
      <div className="chart-meta">
        <div>
          <h2 className="section-title">{definition.chartTitle}</h2>
          <p className="section-sub">
            {live
              ? `Live Open-Meteo forecast${modelKey ? ` · ${modelKey}` : ""} · Not from the Lahore-trained model`
              : `${familyLabel(family)} champion · ${modelKey ?? "model key unavailable"} · Predicted values`}
          </p>
        </div>
        <span className="chip chip--neutral">{metricUnit(metric, units)}</span>
      </div>

      <svg
        className="forecast-chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`${definition.chartTitle}. Minimum ${formatMetricValue(metric, minValue, units, true)}, maximum ${formatMetricValue(metric, maxValue, units, true)}, latest ${formatMetricValue(metric, values[values.length - 1], units, true)}.`}
      >
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor="#94a3b8" stopOpacity="0.35" />
            <stop offset="100%" stopColor="#e2e8f0" stopOpacity="0.08" />
          </linearGradient>
        </defs>

        {gridFractions.map((fraction) => {
          const y = PAD.top + fraction * INNER_H;
          const value = high - fraction * (high - low);
          return (
            <g key={fraction}>
              <line
                x1={PAD.left}
                y1={y}
                x2={PAD.left + INNER_W}
                y2={y}
                stroke="#e2e8f0"
                strokeWidth="1"
              />
              <text
                x={PAD.left - 10}
                y={y + 4}
                textAnchor="end"
                className="chart-axis-label"
              >
                {formatMetricValue(metric, value, units)}
              </text>
            </g>
          );
        })}

        {tickIndexes(hourly.length).map((index) => {
          const date = parseUtc(hourly[index]?.forecast_time_utc ?? null);
          return (
            <g key={index}>
              <line
                x1={xOf(index)}
                y1={PAD.top}
                x2={xOf(index)}
                y2={PAD.top + INNER_H}
                stroke="#f1f5f9"
                strokeWidth="1"
              />
              <text
                x={xOf(index)}
                y={HEIGHT - 12}
                textAnchor="middle"
                className="chart-axis-label"
              >
                {formatPktHour(date, timeZone)}
              </text>
            </g>
          );
        })}

        <polygon points={area} fill={`url(#${gradientId})`} />
        <polyline
          points={line}
          fill="none"
          stroke="#0f172a"
          strokeWidth="2.6"
          strokeLinecap="round"
          strokeLinejoin="round"
        />

        {peak.index >= 0 && points[peak.index] && (
          <g>
            <circle
              cx={points[peak.index].x}
              cy={points[peak.index].y}
              r="5"
              fill="#0f172a"
              stroke="#ffffff"
              strokeWidth="2"
            />
            <text
              x={Math.min(
                WIDTH - 70,
                Math.max(PAD.left + 30, points[peak.index].x),
              )}
              y={Math.max(14, points[peak.index].y - 10)}
              textAnchor="middle"
              className="chart-point-label"
            >
              Peak {formatMetricValue(metric, peak.value, units, true)}
            </text>
          </g>
        )}

        <circle
          cx={points[points.length - 1].x}
          cy={points[points.length - 1].y}
          r="3.5"
          fill="#ffffff"
          stroke="#0f172a"
          strokeWidth="2"
        />
      </svg>

      <div className="chart-foot">
        <span className="chart-legend">
          <span className="chart-legend__line" aria-hidden="true" />
          Latest: {formatMetricValue(metric, values[values.length - 1], units, true)}
        </span>
        <span className="chart-legend">
          Peak: {formatMetricValue(metric, peak.value, units, true)} at {peakTime}
        </span>
        <span className="chart-legend">
          Last target hour:{" "}
          {latestDate ? formatPktTime(latestDate, timeZone) : "—"}
        </span>
      </div>
    </div>
  );
}
