import { useEffect, useId, useState } from "react";

import type { ForecastPoint } from "../api";
import {
  dayBoundsUtc,
  formatChartHour,
  formatPktDate,
  formatPktTime,
  parseUtc,
} from "../lib/format";
import {
  familyLabel,
  formatMetricValue,
  METRIC_IDS,
  METRICS,
  metricUnit,
  metricValue,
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
  actualHourly?: ForecastPoint[];
  currentPoint?: ForecastPoint | null;
}

const WIDTH = 720;
const HEIGHT = 230;
const PAD = { top: 20, right: 18, bottom: 34, left: 52 };
const INNER_W = WIDTH - PAD.left - PAD.right;
const INNER_H = HEIGHT - PAD.top - PAD.bottom;
const DAY_TICK_FRACTIONS = [0, 1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6, 1];

interface TimedRow {
  row: ForecastPoint;
  timeMs: number;
}

interface ChartDatum extends TimedRow {
  kind: "actual" | "predicted";
  value: number;
}

function tickIndexes(count: number): number[] {
  if (count <= 1) return count === 1 ? [0] : [];
  const ticks = Math.min(7, count);
  const indexes = new Set<number>();
  for (let i = 0; i < ticks; i += 1) {
    indexes.add(Math.round((i * (count - 1)) / (ticks - 1)));
  }
  return [...indexes];
}

function rowTimeMs(row: ForecastPoint): number {
  return parseUtc(row.forecast_time_utc ?? null)?.getTime() ?? Number.NaN;
}

function dedupeByTime(rows: ForecastPoint[]): TimedRow[] {
  const map = new Map<number, ForecastPoint>();
  for (const row of rows) {
    const timeMs = rowTimeMs(row);
    if (Number.isFinite(timeMs)) map.set(timeMs, row);
  }
  return [...map.entries()]
    .map(([timeMs, row]) => ({ row, timeMs }))
    .sort((a, b) => a.timeMs - b.timeMs);
}

export function ForecastChart({
  hourly,
  metric,
  units,
  modelKey,
  family,
  timeZone,
  live = false,
  actualHourly,
  currentPoint,
}: ForecastChartProps) {
  const gradientId = useId().replace(/:/g, "");
  const [now, setNow] = useState(() => Date.now());
  const [hoverIndex, setHoverIndex] = useState<number | null>(null);
  const definition = METRICS[metric];

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 120_000);
    return () => window.clearInterval(timer);
  }, []);

  // Build the local calendar day (12:00 AM to 12:00 AM) series from observed
  // actuals up to now and predicted rows after now.
  const { start: dayStart, end: dayEnd } = dayBoundsUtc(new Date(now), timeZone);
  const domainStartDefault = dayStart.getTime();
  const domainEndDefault = dayEnd.getTime();

  const actualRows = dedupeByTime([
    ...(actualHourly ?? []),
    ...(currentPoint ? [currentPoint] : []),
  ]).filter(
    (item) =>
      item.timeMs >= domainStartDefault &&
      item.timeMs <= domainEndDefault &&
      item.timeMs <= now,
  );

  let predictedRows = dedupeByTime(hourly).filter(
    (item) =>
      item.timeMs > now &&
      item.timeMs <= domainEndDefault &&
      item.timeMs >= domainStartDefault,
  );

  let domainStart = domainStartDefault;
  let domainEnd = domainEndDefault;
  let isDayView = true;
  let actualData = actualRows;
  let predictedData = predictedRows;

  if (actualData.length === 0 && predictedData.length === 0) {
    // Stale forecast fallback: keep the raw forecast window visible even when
    // its target times do not overlap the current local day.
    const raw = dedupeByTime(hourly);
    if (raw.length === 0) {
      return (
        <div className="chart-empty" role="status">
          No forecast rows are available for this family yet.
        </div>
      );
    }
    isDayView = false;
    domainStart = raw[0].timeMs;
    domainEnd = raw[raw.length - 1].timeMs;
    if (domainEnd <= domainStart) domainEnd = domainStart + 3_600_000;
    actualData = raw.filter((item) => item.timeMs <= now);
    predictedData = raw.filter((item) => item.timeMs > now);
  }

  if (actualData.length === 0 && predictedData.length === 0) {
    return (
      <div className="chart-empty" role="status">
        No forecast rows are available for this family yet.
      </div>
    );
  }

  const data: ChartDatum[] = [
    ...actualData.map((item) => ({
      ...item,
      kind: "actual" as const,
      value: metricValue(item.row.predictions, metric, units),
    })),
    ...predictedData.map((item) => ({
      ...item,
      kind: "predicted" as const,
      value: metricValue(item.row.predictions, metric, units),
    })),
  ].sort((a, b) => a.timeMs - b.timeMs);

  const values = data.map((item) => item.value);
  const minValue = Math.min(...values);
  const maxValue = Math.max(...values);
  const spread = maxValue - minValue;
  const padding =
    spread === 0 ? Math.max(1, Math.abs(maxValue) * 0.1) : spread * 0.12;
  const low = minValue - padding;
  const high = maxValue + padding;
  const xOfTime = (timeMs: number) =>
    PAD.left +
    Math.min(
      1,
      Math.max(0, (timeMs - domainStart) / (domainEnd - domainStart)),
    ) *
      INNER_W;
  const yOf = (value: number) =>
    PAD.top + (1 - (value - low) / (high - low)) * INNER_H;

  const chartPoints = data.map((item) => ({
    ...item,
    x: xOfTime(item.timeMs),
    y: yOf(item.value),
  }));
  const actualPoints = chartPoints.filter((item) => item.kind === "actual");
  const predictedPoints = chartPoints.filter(
    (item) => item.kind === "predicted",
  );
  const toLine = (list: Array<{ x: number; y: number }>) =>
    list
      .map((point) => `${point.x.toFixed(1)},${point.y.toFixed(1)}`)
      .join(" ");
  const allLine = toLine(chartPoints);
  const area = `${PAD.left},${PAD.top + INNER_H} ${allLine} ${PAD.left + INNER_W},${PAD.top + INNER_H}`;

  const livePoint =
    actualPoints.length > 0
      ? (actualPoints[actualPoints.length - 1] ?? null)
      : null;

  const activeHoverIndex =
    hoverIndex !== null && hoverIndex < chartPoints.length ? hoverIndex : null;
  const hoverPoint =
    activeHoverIndex !== null ? (chartPoints[activeHoverIndex] ?? null) : null;
  const hoverDate = hoverPoint
    ? parseUtc(hoverPoint.row.forecast_time_utc ?? null)
    : null;

  const updateHover = (clientX: number, target: SVGSVGElement) => {
    const rect = target.getBoundingClientRect();
    if (rect.width <= 0 || chartPoints.length === 0) return;
    const xView = ((clientX - rect.left) / rect.width) * WIDTH;
    let bestIndex = 0;
    let bestDistance = Number.POSITIVE_INFINITY;
    chartPoints.forEach((point, index) => {
      const distance = Math.abs(point.x - xView);
      if (distance < bestDistance) {
        bestDistance = distance;
        bestIndex = index;
      }
    });
    setHoverIndex(bestIndex);
  };

  let peakIndex = 0;
  chartPoints.forEach((point, index) => {
    if (point.value > (chartPoints[peakIndex]?.value ?? Number.NEGATIVE_INFINITY)) {
      peakIndex = index;
    }
  });
  const peakPoint = chartPoints[peakIndex] ?? null;
  const peakTime = formatPktTime(
    peakPoint ? new Date(peakPoint.timeMs) : null,
    timeZone,
  );

  const lastPredicted =
    predictedPoints.length > 0
      ? predictedPoints[predictedPoints.length - 1]
      : chartPoints[chartPoints.length - 1];
  const latestDate = lastPredicted ? new Date(lastPredicted.timeMs) : null;
  const gridFractions = [0, 0.25, 0.5, 0.75, 1];
  const ticks = isDayView
    ? DAY_TICK_FRACTIONS.map((fraction) => {
        const timeMs = domainStart + fraction * (domainEnd - domainStart);
        return { timeMs, x: xOfTime(timeMs) };
      })
    : tickIndexes(chartPoints.length).map((index) => {
        const point = chartPoints[index] as ChartDatum & { x: number; y: number };
        return { timeMs: point.timeMs, x: point.x };
      });

  const chartTransitionKey = `${metric}-${family}-${live ? "live" : "ml"}-${units.temp}-${units.wind}-${units.rain}`;

  return (
    <div key={chartTransitionKey} className="chart-wrap chart-swap">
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

      <div className="chart-plot">
      <svg
        className="forecast-chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`${definition.chartTitle}. Minimum ${formatMetricValue(metric, minValue, units, true)}, maximum ${formatMetricValue(metric, maxValue, units, true)}, latest ${formatMetricValue(metric, values[values.length - 1], units, true)}.`}
        onPointerMove={(event) => updateHover(event.clientX, event.currentTarget)}
        onPointerDown={(event) => updateHover(event.clientX, event.currentTarget)}
        onPointerLeave={() => setHoverIndex(null)}
        onPointerCancel={() => setHoverIndex(null)}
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

        {ticks.map((tick, index) => (
          <g key={`${tick.timeMs}-${index}`}>
            <line
              x1={tick.x}
              y1={PAD.top}
              x2={tick.x}
              y2={PAD.top + INNER_H}
              stroke="#f1f5f9"
              strokeWidth="1"
            />
            <text
              x={tick.x}
              y={HEIGHT - 12}
              textAnchor={
                index === 0
                  ? "start"
                  : index === ticks.length - 1
                    ? "end"
                    : "middle"
              }
              className="chart-axis-label"
            >
              {formatChartHour(new Date(tick.timeMs), timeZone)}
            </text>
          </g>
        ))}

        <polygon points={area} fill={`url(#${gradientId})`} />
        {predictedPoints.length > 1 && (
          <polyline
            points={toLine(predictedPoints)}
            fill="none"
            stroke="#0f172a"
            strokeWidth="2.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}
        {actualPoints.length > 1 && (
          <polyline
            points={toLine(actualPoints)}
            fill="none"
            stroke="#dc2626"
            strokeWidth="2.6"
            strokeLinecap="round"
            strokeLinejoin="round"
          />
        )}

        {peakPoint && (
          <g>
            <circle
              cx={peakPoint.x}
              cy={peakPoint.y}
              r="5"
              fill="#0f172a"
              stroke="#ffffff"
              strokeWidth="2"
            />
            <text
              x={Math.min(WIDTH - 70, Math.max(PAD.left + 30, peakPoint.x))}
              y={Math.max(14, peakPoint.y - 10)}
              textAnchor="middle"
              className="chart-point-label"
            >
              Peak {formatMetricValue(metric, peakPoint.value, units, true)}
            </text>
          </g>
        )}

        {chartPoints.length > 0 && (
          <circle
            cx={chartPoints[chartPoints.length - 1].x}
            cy={chartPoints[chartPoints.length - 1].y}
            r="3.5"
            fill="#ffffff"
            stroke="#0f172a"
            strokeWidth="2"
          />
        )}

        {livePoint && (
          <g className="chart-live">
            <circle
              cx={livePoint.x}
              cy={livePoint.y}
              r="8.5"
              fill="#ef4444"
              opacity="0.16"
            />
            <circle
              cx={livePoint.x}
              cy={livePoint.y}
              r="4.8"
              fill="#dc2626"
              stroke="#ffffff"
              strokeWidth="2"
            />
          </g>
        )}

        {hoverPoint && (
          <g className="chart-hover" pointerEvents="none">
            <line
              x1={hoverPoint.x}
              y1={PAD.top}
              x2={hoverPoint.x}
              y2={PAD.top + INNER_H}
              stroke="#94a3b8"
              strokeWidth="1"
              strokeDasharray="3 3"
            />
            <circle
              cx={hoverPoint.x}
              cy={hoverPoint.y}
              r="4.4"
              fill="#ffffff"
              stroke={hoverPoint.kind === "actual" ? "#dc2626" : "#0f172a"}
              strokeWidth="2.2"
            />
          </g>
        )}
      </svg>

      {hoverPoint && (
        <div
          className={`chart-tooltip${hoverPoint.x > WIDTH * 0.58 ? " chart-tooltip--left" : ""}`}
          style={{ left: `${(hoverPoint.x / WIDTH) * 100}%` }}
          aria-hidden="true"
        >
          <div className="chart-tooltip__head">
            <div>
              <strong>
                {hoverDate ? formatPktTime(hoverDate, timeZone) : "—"}
              </strong>
              <span>
                {hoverDate ? formatPktDate(hoverDate, false, timeZone) : ""}
              </span>
            </div>
            <span
              className={`chart-tooltip__tag${hoverPoint.kind === "actual" ? " is-live" : ""}`}
            >
              {hoverPoint.kind === "actual" ? "Actual" : "Predicted"}
            </span>
          </div>
          <dl className="chart-tooltip__rows">
            {METRIC_IDS.map((id) => {
              const raw = metricValue(hoverPoint.row.predictions, id, units);
              const formatted = formatMetricValue(id, raw, units, true);
              return (
                <div key={id} className={id === metric ? "is-active" : ""}>
                  <dt>{METRICS[id].shortLabel}</dt>
                  <dd>
                    {formatted}
                    {id === "aqi" ? ` ${metricUnit(id, units)}` : ""}
                  </dd>
                </div>
              );
            })}
          </dl>
        </div>
      )}
      </div>

      <div className="chart-foot">
        <span className="chart-legend">
          <span
            className="chart-legend__line chart-legend__line--live"
            aria-hidden="true"
          />
          Actual · passed
        </span>
        <span className="chart-legend">
          <span className="chart-legend__line" aria-hidden="true" />
          Predicted
        </span>
        <span className="chart-legend">
          Peak: {formatMetricValue(metric, peakPoint?.value ?? 0, units, true)} at{" "}
          {peakTime}
        </span>
        <span className="chart-legend">
          Last target hour:{" "}
          {latestDate ? formatPktTime(latestDate, timeZone) : "—"}
        </span>
      </div>
    </div>
  );
}
