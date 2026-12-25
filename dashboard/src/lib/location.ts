import type { ForecastPayload, ForecastPoint, PredictionMap } from "../api";

export interface LocationOption {
  id: string;
  name: string;
  admin1?: string;
  country?: string;
  countryCode: string;
  latitude: number;
  longitude: number;
  timezone: string;
  trained?: boolean;
}

export const LAHORE_LOCATION: LocationOption = {
  id: "trained-lahore",
  name: "Lahore",
  admin1: "Punjab",
  country: "Pakistan",
  countryCode: "PK",
  latitude: 31.558,
  longitude: 74.35071,
  timezone: "Asia/Karachi",
  trained: true,
};

export function isLahoreLocation(location: LocationOption): boolean {
  if (location.trained) return true;
  return (
    location.countryCode.toUpperCase() === "PK" &&
    Math.abs(location.latitude - LAHORE_LOCATION.latitude) < 0.35 &&
    Math.abs(location.longitude - LAHORE_LOCATION.longitude) < 0.35
  );
}

interface GeocodingResult {
  id?: number;
  name?: string;
  admin1?: string;
  country?: string;
  country_code?: string;
  latitude?: number;
  longitude?: number;
  timezone?: string;
}

interface GeocodingResponse {
  results?: GeocodingResult[];
}

export async function searchLocations(
  query: string,
  signal?: AbortSignal,
): Promise<LocationOption[]> {
  const text = query.trim();
  if (text.length < 2) return [];
  const url = new URL("https://geocoding-api.open-meteo.com/v1/search");
  url.searchParams.set("name", text);
  url.searchParams.set("count", "6");
  url.searchParams.set("language", "en");
  url.searchParams.set("format", "json");
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Location search failed (HTTP ${response.status}).`);
  }
  const payload = (await response.json()) as GeocodingResponse;
  return (payload.results ?? [])
    .filter(
      (item) =>
        typeof item.name === "string" &&
        typeof item.latitude === "number" &&
        typeof item.longitude === "number",
    )
    .map((item) => ({
      id: String(item.id ?? `${item.latitude},${item.longitude}`),
      name: item.name as string,
      admin1: item.admin1,
      country: item.country,
      countryCode: item.country_code ?? "",
      latitude: item.latitude as number,
      longitude: item.longitude as number,
      timezone: item.timezone ?? "UTC",
    }));
}

interface OpenMeteoHourly {
  time?: string[];
  temperature_2m?: Array<number | null>;
  relative_humidity_2m?: Array<number | null>;
  wind_speed_10m?: Array<number | null>;
  uv_index?: Array<number | null>;
  precipitation?: Array<number | null>;
  precipitation_probability?: Array<number | null>;
}

interface OpenMeteoCurrent {
  time?: string;
  temperature_2m?: number | null;
  relative_humidity_2m?: number | null;
  wind_speed_10m?: number | null;
  uv_index?: number | null;
  precipitation?: number | null;
}

interface OpenMeteoWeatherResponse {
  hourly?: OpenMeteoHourly;
  current?: OpenMeteoCurrent;
}

interface OpenMeteoAirResponse {
  hourly?: {
    time?: string[];
    us_aqi?: Array<number | null>;
  };
  current?: {
    time?: string;
    us_aqi?: number | null;
    pm2_5?: number | null;
  };
}

export interface LiveWeatherData {
  forecast: ForecastPayload;
  actualHourly: ForecastPoint[];
  current: ForecastPoint | null;
}

function toUtcIso(value: string): string | null {
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(value)) {
    return `${value}:00Z`;
  }
  if (/^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$/.test(value)) {
    return `${value}Z`;
  }
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? null : new Date(parsed).toISOString();
}

function finiteOrNull(value: unknown): number | null {
  const number = typeof value === "number" ? value : Number(value);
  return Number.isFinite(number) ? number : null;
}

function makePredictions(input: {
  aqi: number;
  temp: number;
  humidity: number;
  wind: number;
  uv: number;
  precip: number;
  precipProb: number;
}): PredictionMap {
  return {
    y_aqi: input.aqi,
    y_temp: input.temp,
    y_humidity: input.humidity,
    y_uv_index: input.uv,
    y_wind_speed: input.wind,
    y_raining: Math.min(1, Math.max(0, input.precipProb / 100)),
    y_rain_wet_mm: Math.log1p(Math.max(0, input.precip)),
    __rain_mm_value: Math.max(0, input.precip),
    __rain_prob_value: Math.min(100, Math.max(0, input.precipProb)),
  };
}

export async function fetchLiveWeather(
  location: LocationOption,
  signal?: AbortSignal,
): Promise<LiveWeatherData> {
  const weatherUrl = new URL("https://api.open-meteo.com/v1/forecast");
  weatherUrl.searchParams.set("latitude", String(location.latitude));
  weatherUrl.searchParams.set("longitude", String(location.longitude));
  weatherUrl.searchParams.set(
    "hourly",
    [
      "temperature_2m",
      "relative_humidity_2m",
      "wind_speed_10m",
      "uv_index",
      "precipitation",
      "precipitation_probability",
    ].join(","),
  );
  weatherUrl.searchParams.set(
    "current",
    "temperature_2m,relative_humidity_2m,wind_speed_10m,uv_index,precipitation",
  );
  weatherUrl.searchParams.set("wind_speed_unit", "ms");
  weatherUrl.searchParams.set("past_days", "1");
  weatherUrl.searchParams.set("forecast_days", "2");
  weatherUrl.searchParams.set("timezone", "UTC");

  const airUrl = new URL("https://air-quality-api.open-meteo.com/v1/air-quality");
  airUrl.searchParams.set("latitude", String(location.latitude));
  airUrl.searchParams.set("longitude", String(location.longitude));
  airUrl.searchParams.set("hourly", "us_aqi");
  airUrl.searchParams.set("current", "us_aqi,pm2_5");
  airUrl.searchParams.set("past_days", "1");
  airUrl.searchParams.set("forecast_days", "2");
  airUrl.searchParams.set("timezone", "UTC");

  const [weatherResponse, airResponse] = await Promise.all([
    fetch(weatherUrl, { signal }),
    fetch(airUrl, { signal }),
  ]);
  if (!weatherResponse.ok) {
    throw new Error(
      `Live weather forecast failed (HTTP ${weatherResponse.status}).`,
    );
  }
  if (!airResponse.ok) {
    throw new Error(
      `Live air-quality forecast failed (HTTP ${airResponse.status}).`,
    );
  }

  const weather = (await weatherResponse.json()) as OpenMeteoWeatherResponse;
  const air = (await airResponse.json()) as OpenMeteoAirResponse;
  const hourly = weather.hourly;
  if (!hourly?.time || hourly.time.length === 0) {
    throw new Error("Live weather forecast returned no hourly rows.");
  }

  const aqiByHour = new Map<number, number>();
  (air.hourly?.time ?? []).forEach((time, index) => {
    const iso = toUtcIso(time);
    const aqi = finiteOrNull(air.hourly?.us_aqi?.[index]);
    if (iso && aqi !== null) aqiByHour.set(Date.parse(iso), aqi);
  });

  const nowHour = new Date();
  nowHour.setUTCMinutes(0, 0, 0);
  const issueTime = nowHour.toISOString();

  const allRows: ForecastPoint[] = [];
  for (let index = 0; index < hourly.time.length; index += 1) {
    const iso = toUtcIso(hourly.time[index] ?? "");
    if (!iso) continue;
    const timeMs = Date.parse(iso);
    if (Number.isNaN(timeMs)) continue;

    const temp = finiteOrNull(hourly.temperature_2m?.[index]);
    const humidity = finiteOrNull(hourly.relative_humidity_2m?.[index]);
    const wind = finiteOrNull(hourly.wind_speed_10m?.[index]);
    const uv = finiteOrNull(hourly.uv_index?.[index]);
    const precip = finiteOrNull(hourly.precipitation?.[index]) ?? 0;
    const precipProb =
      finiteOrNull(hourly.precipitation_probability?.[index]) ?? 0;
    const aqi = aqiByHour.get(timeMs) ?? null;
    if (
      temp === null ||
      humidity === null ||
      wind === null ||
      uv === null ||
      aqi === null
    ) {
      continue;
    }

    allRows.push({
      issue_time_utc: issueTime,
      forecast_time_utc: iso,
      model_key: "open-meteo-live",
      predictions: makePredictions({
        aqi,
        temp,
        humidity,
        wind,
        uv,
        precip,
        precipProb,
      }),
    });
  }

  const futureRows = allRows
    .filter((row) => {
      const timeMs = Date.parse(row.forecast_time_utc ?? "");
      return Number.isFinite(timeMs) && timeMs >= nowHour.getTime();
    })
    .slice(0, 24);
  if (futureRows.length === 0) {
    throw new Error(
      "Live weather and air-quality forecasts did not return matching hourly rows.",
    );
  }

  const actualHourly = allRows.filter((row) => {
    const timeMs = Date.parse(row.forecast_time_utc ?? "");
    return Number.isFinite(timeMs) && timeMs < nowHour.getTime();
  });

  let currentPoint: ForecastPoint | null = null;
  const currentWeather = weather.current;
  const currentIso = currentWeather?.time ? toUtcIso(currentWeather.time) : null;
  if (currentIso) {
    const currentMs = Date.parse(currentIso);
    const hourKey = Math.floor(currentMs / 3_600_000) * 3_600_000;
    const nearest = allRows.find(
      (row) => Date.parse(row.forecast_time_utc ?? "") === hourKey,
    );
    const nearestPreds = nearest?.predictions ?? {};
    const temp = finiteOrNull(currentWeather?.temperature_2m) ?? finiteOrNull(nearestPreds.y_temp);
    const humidity =
      finiteOrNull(currentWeather?.relative_humidity_2m) ??
      finiteOrNull(nearestPreds.y_humidity);
    const wind =
      finiteOrNull(currentWeather?.wind_speed_10m) ??
      finiteOrNull(nearestPreds.y_wind_speed);
    const uv =
      finiteOrNull(currentWeather?.uv_index) ??
      finiteOrNull(nearestPreds.y_uv_index);
    const precip =
      finiteOrNull(currentWeather?.precipitation) ??
      finiteOrNull(nearestPreds.__rain_mm_value) ??
      0;
    const precipProb =
      finiteOrNull(nearestPreds.__rain_prob_value) ??
      (finiteOrNull(nearestPreds.y_raining) ?? 0) * 100;
    const aqi =
      finiteOrNull(air.current?.us_aqi) ??
      aqiByHour.get(hourKey) ??
      finiteOrNull(nearestPreds.y_aqi);
    if (
      temp !== null &&
      humidity !== null &&
      wind !== null &&
      uv !== null &&
      aqi !== null
    ) {
      currentPoint = {
        issue_time_utc: currentIso,
        forecast_time_utc: currentIso,
        model_key: "open-meteo-live",
        predictions: makePredictions({
          aqi,
          temp,
          humidity,
          wind,
          uv,
          precip,
          precipProb,
        }),
      };
    }
  }

  return {
    forecast: {
      family: "open-meteo-live",
      champion: null,
      count: futureRows.length,
      latest: futureRows[futureRows.length - 1] ?? null,
      hourly: futureRows,
    },
    actualHourly,
    current: currentPoint,
  };
}
