import type { ForecastPoint, PredictionMap } from "../api";
import { formatPktTime, parseUtc } from "../lib/format";
import {
  beaufortLabel,
  formatMetricValue,
  humidityBand,
  metricCardSummary,
  metricUnit,
  peakPoint,
  rainChancePercent,
  uvSegmentIndex,
  type MetricId,
  type UnitSettings,
} from "../lib/metrics";
import { MetricIcon } from "./MetricIcon";

interface MetricCardProps {
  metric: MetricId;
  hourly: ForecastPoint[];
  units: UnitSettings;
  selected: boolean;
  onSelect: (metric: MetricId) => void;
  timeZone?: string;
}

function clampPercent(value: number): number {
  if (!Number.isFinite(value)) return 0;
  return Math.min(100, Math.max(0, value));
}

function RainGauge({ percent }: { percent: number }) {
  const safe = clampPercent(percent);
  return (
    <svg
      className="metric-card__gauge"
      viewBox="0 0 160 88"
      role="img"
      aria-label={`Wind speed gauge at ${Math.round(safe)} percent of scale`}
    >
      <path
        d="M 22 74 A 58 58 0 0 1 138 74"
        pathLength={100}
        fill="none"
        stroke="#e2e8f0"
        strokeWidth="10"
        strokeLinecap="round"
      />
      <path
        className="metric-card__gauge-arc"
        d="M 22 74 A 58 58 0 0 1 138 74"
        pathLength={100}
        fill="none"
        stroke="#0f172a"
        strokeWidth="10"
        strokeLinecap="round"
        strokeDasharray={`${safe} 100`}
      />
    </svg>
  );
}

export function MetricCard({
  metric,
  hourly,
  units,
  selected,
  onSelect,
  timeZone,
}: MetricCardProps) {
  const summary = metricCardSummary(metric, hourly, units);
  const peak = peakPoint(hourly, metric, units);
  const latestPoint: ForecastPoint | null = hourly[hourly.length - 1] ?? null;
  const latestPredictions: PredictionMap = latestPoint?.predictions ?? {};
  const peakTime = formatPktTime(
    parseUtc(peak.point?.forecast_time_utc ?? null),
    timeZone,
  );
  const maxRainChance = hourly.reduce(
    (max, point) => Math.max(max, rainChancePercent(point.predictions)),
    0,
  );

  let value = "—";
  let unit = metricUnit(metric, units);
  let category = summary.category;
  let foot = "";
  let progress = 0;
  let customBody: React.ReactNode = null;

  switch (metric) {
    case "aqi": {
      value = `${Math.round(summary.latest)}`;
      foot = `Peak ${Math.round(peak.value)} · ${peakTime}`;
      progress = clampPercent((summary.max / 300) * 100);
      break;
    }
    case "temp": {
      value = `${Math.round(summary.latest)}`;
      foot = `Range ${formatMetricValue("temp", summary.min, units)} – ${formatMetricValue("temp", summary.max, units)}`;
      const low = units.temp === "F" ? 32 : 0;
      const high = units.temp === "F" ? 113 : 45;
      progress = clampPercent(((summary.latest - low) / (high - low)) * 100);
      break;
    }
    case "humidity": {
      value = `${Math.round(summary.latest)}`;
      category = `${humidityBand(summary.latest)} humidity`;
      foot = `Range ${Math.round(summary.min)}% – ${Math.round(summary.max)}%`;
      customBody = (
        <span className="segments segments--3" aria-hidden="true">
          {(["Low", "Normal", "High"] as const).map((band) => (
            <span
              key={band}
              className={`segment ${humidityBand(summary.latest) === band ? "is-active" : ""}`}
            >
              <span className="segment__label">{band}</span>
              <span className="segment__bar" />
            </span>
          ))}
        </span>
      );
      break;
    }
    case "wind": {
      const windMs = Number(latestPredictions.y_wind_speed ?? 0);
      value = `${Math.round(summary.latest)}`;
      category = beaufortLabel(Number.isFinite(windMs) ? windMs : 0);
      foot = `Range ${Math.round(summary.min)} – ${Math.round(summary.max)} ${metricUnit("wind", units)}`;
      progress = clampPercent(
        (summary.latest / (units.wind === "mph" ? 37.3 : 60)) * 100,
      );
      customBody = <RainGauge percent={progress} />;
      break;
    }
    case "uv": {
      value = summary.latest.toFixed(1);
      category = summary.category;
      foot = `Peak ${peak.value.toFixed(1)} · ${peakTime}`;
      const current = uvSegmentIndex(summary.latest);
      customBody = (
        <span className="segments segments--5" aria-hidden="true">
          {["0–2", "3–5", "6–7", "8–10", "11+"].map((label, index) => (
            <span
              key={label}
              className={`segment ${index <= current ? "is-active" : ""} ${index === current ? "is-current" : ""}`}
            >
              <span className="segment__label">{label}</span>
              <span className="segment__bar" />
            </span>
          ))}
        </span>
      );
      break;
    }
    case "rain": {
      value = summary.max.toFixed(2);
      category = `Chance ${Math.round(maxRainChance)}%`;
      foot = "Peak hourly accumulation over 24h";
      progress = clampPercent(maxRainChance);
      break;
    }
  }

  const labelMap: Record<MetricId, string> = {
    aqi: "AQI",
    temp: "Temperature",
    humidity: "Humidity",
    uv: "UV Index",
    wind: "Wind Speed",
    rain: "Rain",
  };
  const kickerMap: Record<MetricId, string> = {
    aqi: "Predicted",
    temp: "Predicted",
    humidity: "Predicted",
    uv: "Predicted",
    wind: "Predicted",
    rain: "24h peak",
  };

  return (
    <button
      type="button"
      className={`metric-card ${selected ? "is-selected" : ""}`}
      aria-pressed={selected}
      onClick={() => onSelect(metric)}
      aria-label={`Focus ${labelMap[metric]} forecast on the chart`}
    >
      <span className="metric-card__head">
        <span>
          <span className="metric-card__title">{labelMap[metric]}</span>
          <span className="metric-card__kicker"> {kickerMap[metric]}</span>
        </span>
        <span className="metric-card__icon">
          <MetricIcon metric={metric} size={19} />
        </span>
      </span>

      <span className="metric-card__value-row">
        <span className="metric-card__value">{value}</span>
        <span className="metric-card__unit">{unit}</span>
        <span className="metric-card__category">{category}</span>
      </span>

      {customBody}

      {!customBody && (
        <span className="progress" aria-hidden="true">
          <span
            className="progress__bar"
            style={{ width: `${progress.toFixed(1)}%` }}
          />
        </span>
      )}

      <span className="metric-card__foot">{foot}</span>
    </button>
  );
}
