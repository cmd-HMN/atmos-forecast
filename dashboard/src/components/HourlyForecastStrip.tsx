import { useEffect, useMemo, useRef, useState } from "react";
import {
  ChevronLeft,
  ChevronRight,
  CloudRain,
  Moon,
  Sun,
} from "lucide-react";

import type { ForecastPoint } from "../api";
import {
  dayBoundsUtc,
  formatPktDate,
  formatPktHour,
  formatUtcTime,
  parseUtc,
} from "../lib/format";
import {
  formatMetricValue,
  METRIC_IDS,
  METRICS,
  metricValue,
  rainAmountMm,
  rainChancePercent,
  type MetricId,
  type UnitSettings,
} from "../lib/metrics";
import { MetricIcon } from "./MetricIcon";

const HOUR_MS = 3_600_000;

interface HourlyForecastStripProps {
  hourly: ForecastPoint[];
  actualHourly?: ForecastPoint[];
  currentPoint?: ForecastPoint | null;
  historicalHourly?: ForecastPoint[];
  units: UnitSettings;
  selectedMetric: MetricId;
  timeZone?: string;
}

interface TimelineCell {
  timeMs: number;
  kind: "past" | "current" | "future";
  actual: ForecastPoint | null;
  predicted: ForecastPoint | null;
}

function hourKey(row: ForecastPoint): number | null {
  const ms = parseUtc(row.forecast_time_utc ?? null)?.getTime();
  if (ms === undefined || !Number.isFinite(ms)) return null;
  return Math.floor(ms / HOUR_MS) * HOUR_MS;
}

const compactDateCache = new Map<string, Intl.DateTimeFormat>();
const localHourCache = new Map<string, Intl.DateTimeFormat>();

function compactDateLabel(timeMs: number, timeZone: string): string {
  let fmt = compactDateCache.get(timeZone);
  if (!fmt) {
    fmt = new Intl.DateTimeFormat("en-US", {
      timeZone,
      weekday: "short",
      month: "short",
      day: "numeric",
    });
    compactDateCache.set(timeZone, fmt);
  }
  return fmt.format(new Date(timeMs));
}

function metricValueParts(
  metric: MetricId,
  value: number,
  units: UnitSettings,
): { num: string; unit: string } {
  switch (metric) {
    case "aqi":
      return {
        num: `${Math.round(value)}`,
        unit: units.aqi === "EU" ? "EU" : "US",
      };
    case "temp":
      return {
        num: value.toFixed(1),
        unit: `°${units.temp}`,
      };
    case "humidity":
      return {
        num: `${Math.round(value)}`,
        unit: "%",
      };
    case "uv":
      return { num: value.toFixed(1), unit: "" };
    case "wind":
      return {
        num: value.toFixed(1),
        unit: units.wind === "mph" ? "mph" : "km/h",
      };
    case "rain":
      return {
        num: value.toFixed(2),
        unit: units.rain === "in" ? "in" : "mm",
      };
  }
}

function localHour(timeMs: number, timeZone: string): number {
  let fmt = localHourCache.get(timeZone);
  if (!fmt) {
    fmt = new Intl.DateTimeFormat("en-US", {
      timeZone,
      hour: "numeric",
      hourCycle: "h23",
    });
    localHourCache.set(timeZone, fmt);
  }
  return Number(fmt.format(new Date(timeMs)));
}

function HourGlyph({
  cell,
  timeZone,
}: {
  cell: TimelineCell;
  timeZone: string;
}) {
  const row =
    cell.kind === "future"
      ? cell.predicted ?? cell.actual
      : cell.actual ?? cell.predicted;
  const hour = localHour(cell.timeMs, timeZone);
  const rainy =
    row !== null &&
    (rainChancePercent(row.predictions) >= 45 ||
      rainAmountMm(row.predictions) > 0.05);
  if (rainy) return <CloudRain size={16} strokeWidth={1.9} aria-hidden="true" />;
  if (hour >= 6 && hour < 18) {
    return <Sun size={16} strokeWidth={1.9} aria-hidden="true" />;
  }
  return <Moon size={16} strokeWidth={1.9} aria-hidden="true" />;
}

function buildTimeline(
  hourly: ForecastPoint[],
  actualHourly: ForecastPoint[] | undefined,
  currentPoint: ForecastPoint | null | undefined,
  historicalHourly: ForecastPoint[] | undefined,
  now: number,
  timeZone: string,
): TimelineCell[] {
  const { start: dayStart, end: dayEnd } = dayBoundsUtc(
    new Date(now),
    timeZone,
  );
  const dayStartMs = dayStart.getTime();
  const dayEndMs = dayEnd.getTime();

  const actualMap = new Map<number, ForecastPoint>();
  for (const row of actualHourly ?? []) {
    const key = hourKey(row);
    if (key !== null) actualMap.set(key, row);
  }
  if (currentPoint) {
    const key = hourKey(currentPoint);
    if (key !== null) actualMap.set(key, currentPoint);
  }

  const predictedMap = new Map<number, ForecastPoint>();
  for (const row of historicalHourly ?? []) {
    const key = hourKey(row);
    if (key !== null) predictedMap.set(key, row);
  }
  for (const row of hourly) {
    const key = hourKey(row);
    if (key !== null) predictedMap.set(key, row);
  }

  const keys = new Set<number>();
  actualMap.forEach((_, key) => {
    if (key >= dayStartMs && key < dayEndMs + 24 * HOUR_MS) keys.add(key);
  });
  predictedMap.forEach((_, key) => {
    if (key >= dayStartMs && key < dayEndMs + 24 * HOUR_MS) keys.add(key);
  });

  if (keys.size === 0) {
    actualMap.forEach((_, key) => keys.add(key));
    predictedMap.forEach((_, key) => keys.add(key));
  }

  if (keys.size > 0) {
    const min = Math.min(...keys);
    const max = Math.max(...keys);
    for (let key = Math.ceil(min / HOUR_MS) * HOUR_MS; key <= max; key += HOUR_MS) {
      keys.add(key);
    }
  }

  const cells: TimelineCell[] = [...keys]
    .filter((key) => actualMap.has(key) || predictedMap.has(key))
    .sort((a, b) => a - b)
    .map((timeMs) => {
      const hourEnd = timeMs + HOUR_MS;
      const kind: TimelineCell["kind"] =
        hourEnd <= now ? "past" : timeMs <= now ? "current" : "future";
      return {
        timeMs,
        kind,
        actual: actualMap.get(timeMs) ?? null,
        predicted: predictedMap.get(timeMs) ?? null,
      };
    });

  return cells;
}

export function HourlyForecastStrip({
  hourly,
  actualHourly,
  currentPoint,
  historicalHourly,
  units,
  selectedMetric,
  timeZone,
}: HourlyForecastStripProps) {
  const resolvedZone = timeZone ?? "Asia/Karachi";
  const [now, setNow] = useState(() => Date.now());
  const scrollRef = useRef<HTMLDivElement>(null);
  const [scrollState, setScrollState] = useState({ left: false, right: false });

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 60_000);
    return () => window.clearInterval(timer);
  }, []);

  const cells = useMemo(
    () =>
      buildTimeline(
        hourly,
        actualHourly,
        currentPoint,
        historicalHourly,
        now,
        resolvedZone,
      ),
    [actualHourly, currentPoint, historicalHourly, hourly, now, resolvedZone],
  );
  const cellCount = cells.length;
  const currentKey =
    cells.find((cell) => cell.kind === "current")?.timeMs ?? null;

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    let frame = 0;
    const update = () => {
      if (frame) return;
      frame = window.requestAnimationFrame(() => {
        frame = 0;
        const left = el.scrollLeft > 4;
        const right = el.scrollLeft + el.clientWidth < el.scrollWidth - 4;
        setScrollState((prev) =>
          prev.left === left && prev.right === right ? prev : { left, right },
        );
      });
    };
    update();
    el.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update, { passive: true });
    return () => {
      if (frame) window.cancelAnimationFrame(frame);
      el.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
    };
  }, [cellCount]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el || currentKey === null) return;
    const frame = window.requestAnimationFrame(() => {
      const target = el.querySelector<HTMLElement>('[data-current="true"]');
      if (!target) return;
      const targetLeft = Math.max(
        0,
        target.offsetLeft - (el.clientWidth - target.offsetWidth) / 2,
      );
      el.scrollTo({ left: targetLeft, behavior: "auto" });
    });
    return () => window.cancelAnimationFrame(frame);
  }, [currentKey]);

  const scrollByPage = (direction: -1 | 1) => {
    const el = scrollRef.current;
    if (!el) return;
    const reduceMotion = window.matchMedia?.(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    const amount = Math.max(240, Math.min(420, el.clientWidth * 0.62));
    el.scrollBy({
      left: direction * amount,
      behavior: reduceMotion ? "auto" : "smooth",
    });
  };

  return (
    <section className="hourly-card" aria-label="Hourly forecast timeline">
      <div className="hourly-card__head">
        <h2 className="section-title hourly-card__title">Hourly Forecast Timeline</h2>
        <div className="hourly-card__controls">
          <span className="chip chip--neutral hourly-legend">
            <span className="hourly-legend__live" aria-hidden="true" />
            Live
            <span className="hourly-legend__sep">/</span>
            Predicted
          </span>
          <button
            type="button"
            className="hourly-strip__nav"
            onClick={() => scrollByPage(-1)}
            disabled={!scrollState.left}
            aria-label="Scroll hourly forecast left"
          >
            <ChevronLeft size={16} aria-hidden="true" />
          </button>
          <button
            type="button"
            className="hourly-strip__nav"
            onClick={() => scrollByPage(1)}
            disabled={!scrollState.right}
            aria-label="Scroll hourly forecast right"
          >
            <ChevronRight size={16} aria-hidden="true" />
          </button>
        </div>
      </div>

      {cellCount === 0 ? (
        <div className="empty-inline">No hourly forecast rows are available.</div>
      ) : (
        <div className="hourly-strip-wrap">
          <div
            className="hourly-strip"
            ref={scrollRef}
            role="list"
            tabIndex={0}
            aria-label="Hourly forecast timeline from past actuals to predicted hours"
          >
            {cells.map((cell, globalIndex) => {
              const date = new Date(cell.timeMs);
              const isNow = cell.kind === "current";
              const isPast = cell.kind === "past";
              const hasPair = Boolean(
                cell.kind !== "future" && cell.actual && cell.predicted,
              );
              const modeLabel = isNow
                ? "Now"
                : hasPair
                  ? "Live / Pred"
                  : cell.kind === "future"
                    ? "Predicted"
                    : cell.actual
                      ? "Live"
                      : "Predicted";
              const chanceRow =
                cell.kind === "future"
                  ? cell.predicted ?? cell.actual
                  : cell.actual ?? cell.predicted;
              const rainChance = chanceRow
                ? Math.round(rainChancePercent(chanceRow.predictions))
                : null;
              const ariaParts = METRIC_IDS.map((id) => {
                const actualVal = cell.actual
                  ? metricValue(cell.actual.predictions, id, units)
                  : null;
                const predVal = cell.predicted
                  ? metricValue(cell.predicted.predictions, id, units)
                  : null;
                if (
                  cell.kind !== "future" &&
                  actualVal !== null &&
                  predVal !== null
                ) {
                  return `${METRICS[id].shortLabel} live ${formatMetricValue(id, actualVal, units, true)} predicted ${formatMetricValue(id, predVal, units, true)}`;
                }
                const value = actualVal ?? predVal;
                return `${METRICS[id].shortLabel} ${
                  value !== null
                    ? formatMetricValue(id, value, units, true)
                    : "unavailable"
                }`;
              }).join(", ");
              return (
                <div
                  key={cell.timeMs}
                  role="listitem"
                  data-current={isNow ? "true" : undefined}
                  className={`hour-cell ${
                    isNow ? "is-now" : isPast ? "is-past" : "is-future"
                  }`}
                  style={{
                    animationDelay: `${Math.min(globalIndex, 14) * 26}ms`,
                  }}
                  aria-label={`${formatPktDate(date, true, resolvedZone)} ${formatPktHour(date, resolvedZone)} ${modeLabel}. ${ariaParts}.`}
                  title={`${formatPktHour(date, resolvedZone)} ${resolvedZone} · ${formatUtcTime(date)}`}
                >
                  <div className="hour-cell__top">
                    <div className="hour-cell__when">
                      <span className="hour-cell__date">
                        {compactDateLabel(cell.timeMs, resolvedZone)}
                      </span>
                      <span className="hour-cell__hour">
                        {formatPktHour(date, resolvedZone)}
                      </span>
                    </div>
                    <span className="hour-cell__glyph">
                      <HourGlyph cell={cell} timeZone={resolvedZone} />
                    </span>
                  </div>

                  <div className="hour-cell__meta">
                    <span
                      className={`hour-cell__mode ${
                        isNow ? "is-now" : hasPair ? "is-pair" : ""
                      }`}
                    >
                      {isNow && (
                        <span className="hour-cell__now-dot" aria-hidden="true" />
                      )}
                      {modeLabel}
                    </span>
                    <span className="hour-cell__utc">
                      {formatUtcTime(date)}
                    </span>
                  </div>

                  <div className="hour-cell__metrics">
                    {METRIC_IDS.map((id) => {
                      const actualVal = cell.actual
                        ? metricValue(cell.actual.predictions, id, units)
                        : null;
                      const predVal = cell.predicted
                        ? metricValue(cell.predicted.predictions, id, units)
                        : null;
                      const pair =
                        cell.kind !== "future" &&
                        actualVal !== null &&
                        predVal !== null;
                      const actualParts =
                        actualVal !== null
                          ? metricValueParts(id, actualVal, units)
                          : null;
                      const predParts =
                        predVal !== null
                          ? metricValueParts(id, predVal, units)
                          : null;
                      const singleParts = actualParts ?? predParts;
                      return (
                        <div
                          key={id}
                          className={`hour-metric ${
                            id === selectedMetric ? "is-focus" : ""
                          }`}
                          title={
                            pair && actualVal !== null && predVal !== null
                              ? `${METRICS[id].label}: Live ${formatMetricValue(id, actualVal, units, true)} / Predicted ${formatMetricValue(id, predVal, units, true)}`
                              : `${METRICS[id].label}: ${
                                  (actualVal ?? predVal) !== null
                                    ? formatMetricValue(
                                        id,
                                        (actualVal ?? predVal) as number,
                                        units,
                                        true,
                                      )
                                    : "unavailable"
                                }`
                          }
                        >
                          <span className="hour-metric__label">
                            <MetricIcon metric={id} size={12} />
                            <span>{METRICS[id].shortLabel}</span>
                          </span>
                          <span className="hour-metric__value">
                            {pair && actualParts && predParts ? (
                              <>
                                <span className="is-live">
                                  {actualParts.num}
                                </span>
                                <span className="sep">/</span>
                                <span className="is-pred">
                                  {predParts.num}
                                </span>
                                {actualParts.unit && (
                                  <span className="unit">
                                    {actualParts.unit}
                                  </span>
                                )}
                              </>
                            ) : singleParts ? (
                              <>
                                <span
                                  className={
                                    actualParts ? "is-live" : "is-pred"
                                  }
                                >
                                  {singleParts.num}
                                </span>
                                {singleParts.unit && (
                                  <span className="unit">
                                    {singleParts.unit}
                                  </span>
                                )}
                              </>
                            ) : (
                              <span className="is-pred">—</span>
                            )}
                          </span>
                        </div>
                      );
                    })}
                  </div>

                  <div className="hour-cell__foot">
                    <span>
                      Rain chance{" "}
                      {rainChance !== null ? `${rainChance}%` : "—"}
                    </span>
                    {cell.predicted && cell.kind !== "future" && cell.actual && (
                      <span className="hour-cell__foot-hint">
                        live / predicted
                      </span>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </section>
  );
}
