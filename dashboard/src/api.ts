export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL ?? "").replace(
  /\/$/,
  "",
);

export type ModelFamily =
  | "auto"
  | "baseline"
  | "statistical"
  | "deep"
  | "gbdt"
  | "hybrid";

export interface HealthPayload {
  status: string;
  time_utc: string;
  champion: string | null;
  champion_gain_pct: number | null;
  families: Record<string, string | null>;
  job: {
    running: boolean;
    current_job: string | null;
    last_job: string | null;
    last_run_utc: string | null;
    last_status: string;
    last_error: string | null;
  };
}

export interface Champion {
  registry_key: string;
  family?: string;
  dataset_variant?: string;
  artifact_path?: string;
  mean_rmse_gain_pct?: number;
  val_rmse_gain_pct?: number;
  kpis_beaten?: number;
  kpis_total?: number;
  val_kpis_beaten?: number;
  val_kpis_total?: number;
  sanity_pass?: boolean;
  sanity?: Record<string, boolean>;
  per_target_best?: Record<string, unknown>;
}

export interface LeaderboardRow {
  model: string;
  family?: string;
  dataset?: string;
  mean_rmse_gain_pct?: number;
  val_rmse_gain_pct?: number;
  kpis_beaten?: string | number;
  sanity_pass?: boolean;
  [key: string]: unknown;
}

export interface ModelsPayload {
  active_family: string;
  active_champion: string | null;
  available_families: string[];
  families: Record<
    string,
    {
      champion: Champion | null;
      leaderboard: LeaderboardRow[] | null;
    }
  >;
}

export type PredictionMap = Record<string, number>;

export interface ForecastPoint {
  issue_time_utc: string | null;
  forecast_time_utc: string | null;
  model_key: string | null;
  predictions: PredictionMap;
}

export interface ForecastPayload {
  family: string;
  champion: Champion | null;
  count: number;
  latest: ForecastPoint | null;
  hourly: ForecastPoint[];
}

export interface ReportRecord {
  time_utc?: string;
  trigger?: string;
  headline?: string;
  markdown_body?: string;
  alert_count?: number;
  metrics_included?: string[];
  used_fallback?: boolean;
}

export interface ReportPayload {
  latest: ReportRecord | null;
  markdown: string;
  has_chart: boolean;
  chart_url: string | null;
  history_count: number;
}

export interface Hazard {
  metric: string;
  value: number;
  threshold: number;
  severity: string;
  audiences?: string[];
}

export interface AlertRecord {
  time_utc?: string;
  alert_count?: number;
  hazards?: Hazard[];
  audiences?: Record<string, string[] | string>;
  message?: string;
  used_fallback?: boolean;
}

export interface AlertsPayload {
  hours: number;
  count: number;
  alerts: AlertRecord[];
}

export interface DriftEvent {
  time_utc?: string;
  metric?: string;
  drift_type?: string;
  score?: number;
  threshold?: number;
  action_taken?: string;
}

export interface FailedAgentCall {
  time_utc?: string;
  agent_name?: string;
  provider?: string;
  latency_ms?: number;
  status?: string;
  error?: string;
}

export interface DriftPayload {
  drift_count: number;
  drift_events: DriftEvent[];
  failed_agent_call_count: number;
  failed_agent_calls: FailedAgentCall[];
}

export interface ShapTarget {
  title?: string;
  estimator_key?: string;
  explainer?: string;
  global_top?: Array<{ feature: string; mean_abs_shap: number }>;
  local_top?: Array<{ feature: string; shap_value: number }>;
}

export interface ShapPayload {
  model_key?: string;
  dataset_variant?: string;
  targets?: Record<string, ShapTarget>;
}

export interface LimeTarget {
  title?: string;
  estimator_key?: string;
  local_top?: Array<{ feature: string; weight: number }>;
}

export interface LimeAgreement {
  target: string;
  title?: string;
  overlap_count: number;
  top_k: number;
  overlap_pct: number;
  shared_features?: string[];
}

export interface LimePayload {
  model_key?: string;
  dataset_variant?: string;
  targets?: Record<string, LimeTarget>;
  agreement?: LimeAgreement[];
}

export interface InsightsPayload {
  shap: ShapPayload | null;
  lime: LimePayload | null;
  eda_charts: string[];
  model_charts: string[];
}

export class ApiRequestError extends Error {
  readonly path: string;
  readonly status?: number;
  readonly kind: "http" | "network" | "timeout" | "parse";

  constructor(
    message: string,
    path: string,
    options: {
      status?: number;
      kind?: "http" | "network" | "timeout" | "parse";
    } = {},
  ) {
    super(message);
    this.name = "ApiRequestError";
    this.path = path;
    this.status = options.status;
    this.kind = options.kind ?? "network";
  }
}

async function request<T>(
  path: string,
  signal?: AbortSignal,
  timeoutMs = 45_000,
): Promise<T> {
  const controller = new AbortController();
  let timedOut = false;
  const timer = window.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const abortFromCaller = () => controller.abort();
  signal?.addEventListener("abort", abortFromCaller, { once: true });

  try {
    const response = await fetch(`${API_BASE}${path}`, {
      headers: { Accept: "application/json" },
      signal: controller.signal,
    });
    if (!response.ok) {
      let detail = "";
      try {
        const payload = (await response.json()) as { detail?: unknown };
        if (typeof payload.detail === "string") detail = payload.detail;
      } catch {
        // The response body was not JSON; the status code is still useful.
      }
      throw new ApiRequestError(
        detail || `HTTP ${response.status}`,
        path,
        { status: response.status, kind: "http" },
      );
    }
    try {
      return (await response.json()) as T;
    } catch {
      throw new ApiRequestError("The API returned invalid JSON.", path, {
        kind: "parse",
      });
    }
  } catch (error) {
    if (error instanceof ApiRequestError) throw error;
    if (signal?.aborted) throw error;
    if (timedOut) {
      throw new ApiRequestError(
        `Request timed out after ${Math.round(timeoutMs / 1000)}s.`,
        path,
        { kind: "timeout" },
      );
    }
    throw new ApiRequestError(
      error instanceof Error ? error.message : "Network request failed.",
      path,
      { kind: "network" },
    );
  } finally {
    window.clearTimeout(timer);
    signal?.removeEventListener("abort", abortFromCaller);
  }
}

export const api = {
  health: (signal?: AbortSignal) =>
    request<HealthPayload>("/api/health", signal, 30_000),
  forecast: (family: ModelFamily = "auto", signal?: AbortSignal) =>
    request<ForecastPayload>(
      family === "auto"
        ? "/api/forecast?limit=216"
        : `/api/forecast?limit=216&family=${encodeURIComponent(family)}`,
      signal,
      30_000,
    ),
  forecastHistory: (signal?: AbortSignal) =>
    request<ForecastPayload>(
      "/api/forecast?limit=2000&hours=48",
      signal,
      30_000,
    ),
  githubReport: (signal?: AbortSignal) =>
    request<{ markdown: string }>("/api/github-report", signal, 15_000),
  models: (signal?: AbortSignal) =>
    request<ModelsPayload>("/api/models", signal, 30_000),
  report: (signal?: AbortSignal) =>
    request<ReportPayload>("/api/report", signal, 30_000),
  alerts: (signal?: AbortSignal) =>
    request<AlertsPayload>("/api/alerts?hours=24", signal, 30_000),
  drift: (signal?: AbortSignal) =>
    request<DriftPayload>("/api/drift?limit=50", signal, 30_000),
  insights: (signal?: AbortSignal) =>
    request<InsightsPayload>("/api/insights", signal, 30_000),
};

export function assetUrl(path: string | null | undefined): string | null {
  if (!path) return null;
  if (/^https?:\/\//i.test(path)) return path;
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE}${normalized}`;
}

export function errorMessage(error: unknown): string {
  if (error instanceof ApiRequestError) {
    if (error.status === 401 || error.status === 403) {
      return "The backend rejected authentication. Check HF_TOKEN.";
    }
    if (error.status === 404) return "Not available from this backend yet.";
    if (error.status === 422) return "The backend rejected the request.";
    if (error.kind === "timeout") return "Request timed out.";
    return error.message;
  }
  if (error instanceof Error) return error.message;
  return "Unknown error.";
}
