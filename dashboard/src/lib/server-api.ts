import type {
  AlertsPayload,
  DriftPayload,
  ForecastPayload,
  ForecastPoint,
  HealthPayload,
  InsightsPayload,
  ModelsPayload,
  ReportPayload,
} from "../api";
import type { DashboardSnapshot } from "../types";

const DEFAULT_HF_ORIGIN = "https://cmd-hmn-atmos.hf.space";

export function getSiteUrl(): string {
  const configured =
    process.env.NEXT_PUBLIC_SITE_URL?.trim() ||
    (process.env.VERCEL_PROJECT_PRODUCTION_URL
      ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL.trim()}`
      : "") ||
    (process.env.VERCEL_URL ? `https://${process.env.VERCEL_URL.trim()}` : "");
  return (configured || "https://weather.hafiz-muhammad-noor.site").replace(
    /\/$/,
    "",
  );
}

function getHfOrigin(): string {
  return (process.env.HF_SPACE_URL?.trim() || DEFAULT_HF_ORIGIN).replace(
    /\/$/,
    "",
  );
}

async function fetchUpstreamJson<T>(
  path: string,
  timeoutMs = 3500,
): Promise<T | null> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  const headers = new Headers({ Accept: "application/json" });
  const token = (process.env.HF_TOKEN ?? "").trim();
  if (token) headers.set("Authorization", `Bearer ${token}`);

  try {
    const response = await fetch(`${getHfOrigin()}${path}`, {
      headers,
      signal: controller.signal,
      next: { revalidate: 60 },
    });
    if (!response.ok) return null;
    return (await response.json()) as T;
  } catch {
    return null;
  } finally {
    clearTimeout(timer);
  }
}

export interface InitialDashboardData {
  snapshot: DashboardSnapshot;
  historyHourly: ForecastPoint[];
  githubReportMarkdown: string;
  hasData: boolean;
}

export async function fetchInitialDashboardData(): Promise<InitialDashboardData> {
  const [
    health,
    forecast,
    models,
    report,
    alerts,
    drift,
    insights,
    history,
    githubReport,
  ] = await Promise.all([
    fetchUpstreamJson<HealthPayload>("/api/health", 3000),
    fetchUpstreamJson<ForecastPayload>("/api/forecast?limit=216", 3500),
    fetchUpstreamJson<ModelsPayload>("/api/models", 3500),
    fetchUpstreamJson<ReportPayload>("/api/report", 3500),
    fetchUpstreamJson<AlertsPayload>("/api/alerts?hours=24", 3500),
    fetchUpstreamJson<DriftPayload>("/api/drift?limit=50", 3500),
    fetchUpstreamJson<InsightsPayload>("/api/insights", 3500),
    fetchUpstreamJson<ForecastPayload>("/api/forecast?limit=2000&hours=48", 3500),
    fetchUpstreamJson<{ markdown?: string }>("/api/github-report", 2500),
  ]);

  const snapshot: DashboardSnapshot = {
    health,
    forecast,
    models,
    report,
    alerts,
    drift,
    insights,
  };

  const historyHourly = (history?.hourly ?? []).filter(
    (point) => Object.keys(point.predictions ?? {}).length > 0,
  );
  const hasData = Boolean(health || forecast || models);

  return {
    snapshot,
    historyHourly,
    githubReportMarkdown: githubReport?.markdown ?? "",
    hasData,
  };
}
