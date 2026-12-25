import type { ForecastPoint, PredictionMap } from "../api";

export const METRIC_IDS = [
  "aqi",
  "temp",
  "humidity",
  "uv",
  "wind",
  "rain",
] as const;

export type MetricId = (typeof METRIC_IDS)[number];
export type TempUnit = "C" | "F";
export type AqiUnit = "US" | "EU";
export type WindUnit = "kmh" | "mph";
export type RainUnit = "mm" | "in";

export interface UnitSettings {
  aqi: AqiUnit;
  temp: TempUnit;
  wind: WindUnit;
  rain: RainUnit;
}

export type UnitKey = keyof UnitSettings;
export type UnitValue = UnitSettings[UnitKey];

export const DEFAULT_UNITS: UnitSettings = {
  aqi: "US",
  temp: "C",
  wind: "kmh",
  rain: "mm",
};

export interface UnitOption {
  key: UnitKey;
  value: UnitValue;
  label: string;
}

export function unitOptions(metric: MetricId): UnitOption[] {
  switch (metric) {
    case "aqi":
      return [
        { key: "aqi", value: "US", label: "US" },
        { key: "aqi", value: "EU", label: "EU" },
      ];
    case "temp":
      return [
        { key: "temp", value: "C", label: "°C" },
        { key: "temp", value: "F", label: "°F" },
      ];
    case "wind":
      return [
        { key: "wind", value: "kmh", label: "km/h" },
        { key: "wind", value: "mph", label: "mph" },
      ];
    case "rain":
      return [
        { key: "rain", value: "mm", label: "mm" },
        { key: "rain", value: "in", label: "in" },
      ];
    default:
      return [];
  }
}

export interface MetricDefinition {
  id: MetricId;
  label: string;
  shortLabel: string;
  chartTitle: string;
  unit: string;
}

export const METRICS: Record<MetricId, MetricDefinition> = {
  aqi: {
    id: "aqi",
    label: "AQI",
    shortLabel: "AQI",
    chartTitle: "24-Hour AQI Forecast",
    unit: "US AQI",
  },
  temp: {
    id: "temp",
    label: "Temperature",
    shortLabel: "Temp",
    chartTitle: "24-Hour Temperature Forecast",
    unit: "°C",
  },
  humidity: {
    id: "humidity",
    label: "Humidity",
    shortLabel: "Humidity",
    chartTitle: "24-Hour Humidity Forecast",
    unit: "%",
  },
  uv: {
    id: "uv",
    label: "UV Index",
    shortLabel: "UV",
    chartTitle: "24-Hour UV Index Forecast",
    unit: "UV Index",
  },
  wind: {
    id: "wind",
    label: "Wind Speed",
    shortLabel: "Wind",
    chartTitle: "24-Hour Wind Speed Forecast",
    unit: "km/h",
  },
  rain: {
    id: "rain",
    label: "Rain",
    shortLabel: "Rain",
    chartTitle: "24-Hour Rain Forecast",
    unit: "mm",
  },
};

function finite(value: unknown, fallback = 0): number {
  const number = typeof value === "number" ? value : Number(value);
  return Number.isFinite(number) ? number : fallback;
}

/** Hurdle-rain rule used by the backend agents: rain only counts when y_raining >= 0.5. */
export function rainAmountMm(predictions: PredictionMap): number {
  if (
    typeof predictions.__rain_mm_value === "number" &&
    Number.isFinite(predictions.__rain_mm_value)
  ) {
    return Math.max(0, predictions.__rain_mm_value);
  }
  const probability = finite(predictions.y_raining, 0);
  const wetLog = finite(predictions.y_rain_wet_mm, 0);
  if (probability < 0.5) return 0;
  return Math.max(0, Math.expm1(wetLog));
}

export function rainChancePercent(predictions: PredictionMap): number {
  if (
    typeof predictions.__rain_prob_value === "number" &&
    Number.isFinite(predictions.__rain_prob_value)
  ) {
    return Math.min(100, Math.max(0, predictions.__rain_prob_value));
  }
  return Math.min(100, Math.max(0, finite(predictions.y_raining, 0) * 100));
}

function interpolate(
  value: number,
  input: [number, number],
  output: [number, number],
): number {
  const span = input[1] - input[0];
  if (span <= 0) return output[0];
  const fraction = Math.min(1, Math.max(0, (value - input[0]) / span));
  return output[0] + fraction * (output[1] - output[0]);
}

/** Approximate US AQI to PM2.5 concentration using 2024 EPA breakpoints. */
function usAqiToPm25(aqi: number): number {
  const bands: Array<[[number, number], [number, number]]> = [
    [[0, 50], [0, 9]],
    [[50, 100], [9, 35.4]],
    [[100, 150], [35.4, 55.4]],
    [[150, 200], [55.4, 125.4]],
    [[200, 300], [125.4, 225.4]],
    [[300, 500], [225.4, 325.4]],
  ];
  const clamped = Math.min(500, Math.max(0, aqi));
  for (const [aqiBand, concentration] of bands) {
    if (clamped <= aqiBand[1] || aqiBand[1] === 500) {
      return interpolate(clamped, aqiBand, concentration);
    }
  }
  return 325.4;
}

/** Approximate European AQI (0-20 good ... >100 extremely poor) from PM2.5. */
function pm25ToEuAqi(pm25: number): number {
  const bands: Array<[[number, number], [number, number]]> = [
    [[0, 5], [0, 20]],
    [[5, 15], [20, 40]],
    [[15, 50], [40, 60]],
    [[50, 90], [60, 80]],
    [[90, 140], [80, 100]],
    [[140, 200], [100, 120]],
  ];
  const concentration = Math.max(0, pm25);
  for (const [concentrationBand, indexBand] of bands) {
    if (concentration <= concentrationBand[1] || concentrationBand[1] === 200) {
      return interpolate(concentration, concentrationBand, indexBand);
    }
  }
  return 120;
}

export function aqiValue(usAqi: number, unit: AqiUnit): number {
  if (unit === "US") return usAqi;
  return pm25ToEuAqi(usAqiToPm25(usAqi));
}

export function metricValue(
  predictions: PredictionMap,
  metric: MetricId,
  units: UnitSettings,
): number {
  switch (metric) {
    case "aqi":
      return aqiValue(finite(predictions.y_aqi), units.aqi);
    case "temp": {
      const c = finite(predictions.y_temp);
      return units.temp === "F" ? (c * 9) / 5 + 32 : c;
    }
    case "humidity":
      return finite(predictions.y_humidity);
    case "uv":
      return finite(predictions.y_uv_index);
    case "wind": {
      const ms = finite(predictions.y_wind_speed);
      return units.wind === "mph" ? ms * 2.236936 : ms * 3.6;
    }
    case "rain": {
      const mm = rainAmountMm(predictions);
      return units.rain === "in" ? mm / 25.4 : mm;
    }
  }
}

export function metricValues(
  hourly: ForecastPoint[],
  metric: MetricId,
  units: UnitSettings,
): number[] {
  return hourly.map((point) => metricValue(point.predictions, metric, units));
}

export function metricUnit(metric: MetricId, units: UnitSettings): string {
  switch (metric) {
    case "aqi":
      return units.aqi === "EU" ? "EU AQI" : "US AQI";
    case "temp":
      return units.temp === "F" ? "°F" : "°C";
    case "wind":
      return units.wind === "mph" ? "mph" : "km/h";
    case "rain":
      return units.rain === "in" ? "in" : "mm";
    default:
      return METRICS[metric].unit;
  }
}

export function staticMetricUnit(metric: MetricId): string {
  return METRICS[metric].unit;
}

export function formatMetricValue(
  metric: MetricId,
  value: number,
  units: UnitSettings,
  precise = false,
): string {
  if (!Number.isFinite(value)) return "—";
  switch (metric) {
    case "aqi":
      return `${Math.round(value)}`;
    case "temp":
      return `${value.toFixed(precise ? 1 : 0)}${units.temp === "F" ? "°F" : "°C"}`;
    case "humidity":
      return `${value.toFixed(precise ? 1 : 0)}%`;
    case "uv":
      return value.toFixed(1);
    case "wind":
      return `${value.toFixed(precise ? 1 : 0)} ${units.wind === "mph" ? "mph" : "km/h"}`;
    case "rain":
      return `${value.toFixed(2)} ${units.rain === "in" ? "in" : "mm"}`;
  }
}

export function formatHeroValue(metric: MetricId, value: number): string {
  if (!Number.isFinite(value)) return "—";
  switch (metric) {
    case "aqi":
      return `${Math.round(value)}`;
    case "temp":
      return `${Math.round(value)}°`;
    case "humidity":
      return `${Math.round(value)}%`;
    case "uv":
      return value.toFixed(1);
    case "wind":
      return `${Math.round(value)}`;
    case "rain":
      return value.toFixed(1);
  }
}

export function aqiCategory(value: number, unit: AqiUnit = "US"): string {
  if (unit === "EU") {
    if (value <= 20) return "Good";
    if (value <= 40) return "Fair";
    if (value <= 60) return "Moderate";
    if (value <= 80) return "Poor";
    if (value <= 100) return "Very poor";
    return "Extremely poor";
  }
  if (value <= 50) return "Good";
  if (value <= 100) return "Moderate";
  if (value <= 150) return "Unhealthy for sensitive groups";
  if (value <= 200) return "Unhealthy";
  if (value <= 300) return "Very unhealthy";
  return "Hazardous";
}

export function aqiShortCategory(value: number, unit: AqiUnit = "US"): string {
  const category = aqiCategory(value, unit);
  if (category === "Unhealthy for sensitive groups") return "Sensitive groups";
  return category;
}

export function uvCategory(value: number): string {
  if (value < 3) return "Low";
  if (value < 6) return "Moderate";
  if (value < 8) return "High";
  if (value < 11) return "Very high";
  return "Extreme";
}

export function uvSegmentIndex(value: number): number {
  if (value < 3) return 0;
  if (value < 6) return 1;
  if (value < 8) return 2;
  if (value < 11) return 3;
  return 4;
}

export function humidityBand(value: number): "Low" | "Normal" | "High" {
  if (value < 40) return "Low";
  if (value <= 70) return "Normal";
  return "High";
}

export function beaufortLabel(windMs: number): string {
  if (windMs < 0.3) return "Calm";
  if (windMs < 1.6) return "Light air";
  if (windMs < 3.4) return "Light breeze";
  if (windMs < 5.5) return "Gentle breeze";
  if (windMs < 8.0) return "Moderate breeze";
  if (windMs < 10.8) return "Fresh breeze";
  if (windMs < 13.9) return "Strong breeze";
  return "Strong wind";
}

export function heroSummary(
  metric: MetricId,
  values: number[],
  units: UnitSettings,
  latestPredictions: PredictionMap,
): string {
  if (values.length === 0) return "Forecast unavailable";
  const latest = values[values.length - 1];
  switch (metric) {
    case "aqi":
      return `${aqiShortCategory(latest, units.aqi)} · peak ${Math.round(Math.max(...values))}`;
    case "temp":
      return `Range ${formatMetricValue("temp", Math.min(...values), units)} – ${formatMetricValue("temp", Math.max(...values), units)}`;
    case "humidity":
      return `${humidityBand(latest)} · range ${Math.round(Math.min(...values))}–${Math.round(Math.max(...values))}%`;
    case "uv":
      return `${uvCategory(latest)} · peak ${Math.max(...values).toFixed(1)}`;
    case "wind":
      return `${beaufortLabel(finite(latestPredictions.y_wind_speed) * 1)} · peak ${Math.round(Math.max(...values))} ${metricUnit("wind", units)}`;
    case "rain":
      return `Chance ${Math.round(rainChancePercent(latestPredictions))}% · peak ${Math.max(...values).toFixed(2)} ${metricUnit("rain", units)}`;
  }
}

export function metricCardSummary(
  metric: MetricId,
  hourly: ForecastPoint[],
  units: UnitSettings,
): { latest: number; min: number; max: number; category: string } {
  const values = metricValues(hourly, metric, units);
  const latest = values.length > 0 ? values[values.length - 1] : 0;
  const min = values.length > 0 ? Math.min(...values) : 0;
  const max = values.length > 0 ? Math.max(...values) : 0;
  let category = "";
  switch (metric) {
    case "aqi":
      category = aqiShortCategory(latest, units.aqi);
      break;
    case "temp":
      category = latest <= 15 ? "Cool" : latest <= 25 ? "Mild" : latest <= 35 ? "Warm" : "Hot";
      break;
    case "humidity":
      category = humidityBand(latest);
      break;
    case "uv":
      category = uvCategory(latest);
      break;
    case "wind":
      category = beaufortLabel(
        finite(hourly[hourly.length - 1]?.predictions.y_wind_speed, 0),
      );
      break;
    case "rain":
      category = "24h peak";
      break;
  }
  return { latest, min, max, category };
}

export function peakPoint(
  hourly: ForecastPoint[],
  metric: MetricId,
  units: UnitSettings,
): { index: number; value: number; point: ForecastPoint | null } {
  const values = metricValues(hourly, metric, units);
  if (values.length === 0) return { index: -1, value: 0, point: null };
  let index = 0;
  values.forEach((value, idx) => {
    if (value > values[index]) index = idx;
  });
  return { index, value: values[index], point: hourly[index] ?? null };
}

export function familyLabel(family: string | null | undefined): string {
  if (!family) return "—";
  if (family.toLowerCase() === "gbdt") return "GBDT";
  return family.charAt(0).toUpperCase() + family.slice(1);
}
