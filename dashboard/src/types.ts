export type EngineStatus = "waking" | "live" | "stale" | "empty" | "offline";

export type TabId = "overview" | "models" | "insights" | "drift";

export type RequestedFamily =
  | "auto"
  | "baseline"
  | "statistical"
  | "deep"
  | "gbdt"
  | "hybrid";

export interface DashboardSnapshot {
  health: import("./api").HealthPayload | null;
  forecast: import("./api").ForecastPayload | null;
  models: import("./api").ModelsPayload | null;
  report: import("./api").ReportPayload | null;
  alerts: import("./api").AlertsPayload | null;
  drift: import("./api").DriftPayload | null;
  insights: import("./api").InsightsPayload | null;
}

export type SnapshotKey = keyof DashboardSnapshot;
export type SnapshotErrors = Partial<Record<SnapshotKey, string>>;
