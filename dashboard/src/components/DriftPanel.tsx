import { useMemo } from "react";
import { Activity, AlertTriangle, ScrollText, TimerReset } from "lucide-react";

import type {
  AlertsPayload,
  DriftPayload,
  ForecastPayload,
  ReportPayload,
} from "../api";
import {
  formatLatency,
  formatNumber,
  formatPktDateTime,
  formatUtcTime,
  parseUtc,
  relativeAge,
} from "../lib/format";

interface DriftPanelProps {
  drift: DriftPayload | null;
  driftError?: string;
  alerts: AlertsPayload | null;
  report: ReportPayload | null;
  forecast: ForecastPayload | null;
}

interface AuditEntry {
  key: string;
  time: Date | null;
  source: "Drift" | "Alert" | "Report" | "Forecast";
  event: string;
  detail: string;
}

function metricLabel(metric: string | undefined): string {
  if (!metric) return "Unknown metric";
  return metric.replace(/^y_/, "").replace(/_/g, " ");
}

function timeSortValue(entry: AuditEntry): number {
  return entry.time?.getTime() ?? 0;
}

export function DriftPanel({
  drift,
  driftError,
  alerts,
  report,
  forecast,
}: DriftPanelProps) {
  const driftEvents = drift?.drift_events ?? [];
  const failedCalls = drift?.failed_agent_calls ?? [];

  const latestEvent = driftEvents[driftEvents.length - 1] ?? null;
  const latestEventTime = parseUtc(latestEvent?.time_utc ?? null);

  const actionCounts = useMemo(() => {
    const counts = new Map<string, number>();
    for (const event of driftEvents) {
      const action = event.action_taken || "none";
      counts.set(action, (counts.get(action) ?? 0) + 1);
    }
    return [...counts.entries()].sort((a, b) => b[1] - a[1]);
  }, [driftEvents]);

  const auditEntries = useMemo<AuditEntry[]>(() => {
    const entries: AuditEntry[] = [];
    if (report?.latest) {
      entries.push({
        key: `report-${report.latest.time_utc ?? "latest"}`,
        time: parseUtc(report.latest.time_utc ?? null),
        source: "Report",
        event: report.latest.headline ?? "Briefing stored",
        detail: `Trigger: ${report.latest.trigger ?? "unknown"}${
          report.latest.used_fallback ? " · template fallback" : ""
        } · alerts: ${report.latest.alert_count ?? 0}`,
      });
    }
    for (const [index, alert] of (alerts?.alerts ?? []).entries()) {
      const hazards = (alert.hazards ?? [])
        .map(
          (hazard) =>
            `${hazard.metric.toUpperCase()} ${hazard.value.toFixed(2)} ≥ ${hazard.threshold.toFixed(1)}`,
        )
        .join(", ");
      entries.push({
        key: `alert-${alert.time_utc ?? index}-${index}`,
        time: parseUtc(alert.time_utc ?? null),
        source: "Alert",
        event: hazards || `${alert.alert_count ?? 0} hazard alert(s)`,
        detail: `Audiences: ${
          Object.keys(alert.audiences ?? {}).join(", ") || "none recorded"
        }${alert.used_fallback ? " · template fallback" : ""}`,
      });
    }
    for (const [index, event] of driftEvents.entries()) {
      entries.push({
        key: `drift-${event.time_utc ?? index}-${index}`,
        time: parseUtc(event.time_utc ?? null),
        source: "Drift",
        event: `${metricLabel(event.metric)} · ${event.drift_type ?? "drift"}`,
        detail: `Score ${formatNumber(event.score, 4)} vs threshold ${formatNumber(event.threshold, 4)} · action: ${event.action_taken ?? "none"}`,
      });
    }
    const latestForecast = forecast?.latest;
    if (latestForecast) {
      entries.push({
        key: `forecast-${latestForecast.forecast_time_utc ?? "latest"}`,
        time: parseUtc(latestForecast.issue_time_utc ?? null),
        source: "Forecast",
        event: `${forecast?.count ?? 0} hourly rows · ${forecast?.family ?? "auto"} family`,
        detail: `Model: ${latestForecast.model_key ?? forecast?.champion?.registry_key ?? "—"}`,
      });
    }
    return entries.sort((a, b) => timeSortValue(b) - timeSortValue(a));
  }, [alerts, driftEvents, forecast, report]);

  const uniqueMetrics = new Set(driftEvents.map((event) => event.metric)).size;

  return (
    <div className="panel-stack">
      {driftError && (
        <div className="inline-error">Drift endpoint unavailable: {driftError}</div>
      )}

      <div className="summary-grid">
        <article className="card drift-monitor">
          <div className="card-head">
            <div>
              <span className="kicker">
                <Activity size={13} aria-hidden="true" /> Drift monitor
              </span>
              <h2 className="section-title">Drift &amp; Failure Snapshot</h2>
              <p className="section-sub">
                Source: /api/drift (latest 50 drift events and failed agent
                calls)
              </p>
            </div>
            <span
              className={`chip ${
                driftEvents.length > 0 || failedCalls.length > 0
                  ? "chip--warn"
                  : "chip--ok"
              }`}
            >
              {driftEvents.length > 0 || failedCalls.length > 0
                ? "Attention"
                : "Clear"}
            </span>
          </div>

          <dl className="stat-strip">
            <div>
              <dt>Drift events</dt>
              <dd>{drift ? drift.drift_count : "—"}</dd>
            </div>
            <div>
              <dt>Affected targets</dt>
              <dd>{drift ? uniqueMetrics : "—"}</dd>
            </div>
            <div>
              <dt>Failed / fallback agent calls</dt>
              <dd>{drift ? drift.failed_agent_call_count : "—"}</dd>
            </div>
            <div>
              <dt>Latest drift event</dt>
              <dd>
                {latestEventTime
                  ? relativeAge(latestEventTime)
                  : "None recorded"}
              </dd>
            </div>
          </dl>

          {latestEvent ? (
            <div className="detail-callout">
              <strong>
                Latest: {metricLabel(latestEvent.metric)} ·{" "}
                {latestEvent.drift_type ?? "drift"}
              </strong>
              <p>
                Score {formatNumber(latestEvent.score, 4)} against threshold{" "}
                {formatNumber(latestEvent.threshold, 4)} · action{" "}
                <span className="mono">{latestEvent.action_taken ?? "none"}</span>
                {latestEventTime ? ` · ${formatPktDateTime(latestEventTime)}` : ""}
              </p>
            </div>
          ) : (
            <div className="empty-inline">
              No drift events have been recorded in the ledger yet.
            </div>
          )}

          <p className="note-line">
            Data-drift PSI and per-run model-drift RMSE series are not exposed
            by /api/drift; only stored event scores and thresholds are shown.
          </p>
        </article>

        <article className="card drift-actions">
          <div className="card-head">
            <div>
              <span className="kicker">
                <TimerReset size={13} aria-hidden="true" /> Actions
              </span>
              <h2 className="section-title">Actions Triggered By Drift</h2>
              <p className="section-sub">
                Aggregated from the returned drift events
              </p>
            </div>
          </div>

          {actionCounts.length === 0 ? (
            <div className="empty-inline">
              No actions have been triggered by drift events.
            </div>
          ) : (
            <ul className="action-list">
              {actionCounts.map(([action, count]) => (
                <li key={action}>
                  <span
                    className={`dot ${action === "none" ? "dot--muted" : "dot--warn"}`}
                    aria-hidden="true"
                  />
                  <span>
                    <strong>{action}</strong> · {count} event
                    {count === 1 ? "" : "s"}
                  </span>
                </li>
              ))}
            </ul>
          )}

          <div className="detail-callout detail-callout--soft">
            <strong>Active hazard alerts</strong>
            <p>
              {alerts
                ? `${alerts.count} active alert record(s) in the last ${alerts.hours} hours.`
                : "Alert feed unavailable."}
            </p>
          </div>
        </article>
      </div>

      <article className="card table-card">
        <div className="card-head">
          <div>
            <span className="kicker">
              <AlertTriangle size={13} aria-hidden="true" /> Failures
            </span>
            <h2 className="section-title">Failed &amp; Fallback Agent Calls</h2>
            <p className="section-sub">
              Non-OK agent calls returned by /api/drift · up to 50 records
            </p>
          </div>
          <span
            className={`chip ${failedCalls.length > 0 ? "chip--error" : "chip--ok"}`}
          >
            {failedCalls.length} record{failedCalls.length === 1 ? "" : "s"}
          </span>
        </div>

        {failedCalls.length === 0 ? (
          <div className="empty-inline">
            No failed or fallback agent calls were returned.
          </div>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Time (PKT)</th>
                  <th scope="col">Agent</th>
                  <th scope="col">Provider</th>
                  <th scope="col">Status</th>
                  <th scope="col">Latency</th>
                  <th scope="col">Error</th>
                </tr>
              </thead>
              <tbody>
                {failedCalls
                  .slice()
                  .reverse()
                  .map((call, index) => {
                    const time = parseUtc(call.time_utc ?? null);
                    return (
                      <tr key={`${call.time_utc ?? "call"}-${index}`}>
                        <td className="mono">
                          {time ? formatPktDateTime(time) : "—"}
                        </td>
                        <td>{call.agent_name ?? "—"}</td>
                        <td className="mono text-muted">
                          {call.provider ?? "—"}
                        </td>
                        <td>
                          <span className="chip chip--error">
                            {call.status ?? "unknown"}
                          </span>
                        </td>
                        <td className="mono">
                          {formatLatency(call.latency_ms)}
                        </td>
                        <td className="error-cell">{call.error || "—"}</td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>
        )}
      </article>

      <article className="card table-card">
        <div className="card-head">
          <div>
            <span className="kicker">
              <ScrollText size={13} aria-hidden="true" /> Audit
            </span>
            <h2 className="section-title">Ledger Audit Trail</h2>
            <p className="section-sub">
              Combined timeline of stored report, active alerts, drift events,
              and forecast issue metadata
            </p>
          </div>
          <span className="chip chip--neutral">
            {auditEntries.length} entr{auditEntries.length === 1 ? "y" : "ies"}
          </span>
        </div>

        {auditEntries.length === 0 ? (
          <div className="empty-inline">
            No audit events are available from the current endpoints.
          </div>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Time (PKT)</th>
                  <th scope="col">Time (UTC)</th>
                  <th scope="col">Source</th>
                  <th scope="col">Event</th>
                  <th scope="col">Details</th>
                </tr>
              </thead>
              <tbody>
                {auditEntries.slice(0, 20).map((entry) => (
                  <tr key={entry.key}>
                    <td className="mono">
                      {entry.time ? formatPktDateTime(entry.time) : "—"}
                    </td>
                    <td className="mono text-muted">
                      {entry.time ? formatUtcTime(entry.time) : "—"}
                    </td>
                    <td>
                      <span
                        className={`chip chip--${
                          entry.source === "Drift"
                            ? "warn"
                            : entry.source === "Alert"
                              ? "neutral"
                              : "neutral"
                        }`}
                      >
                        {entry.source}
                      </span>
                    </td>
                    <td>{entry.event}</td>
                    <td className="text-muted">{entry.detail}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="note-line">
          The API does not expose a complete agent decision timeline or a
          successful-call audit log, so this view lists only records available
          from the report, alerts, drift, and forecast endpoints.
        </p>
      </article>
    </div>
  );
}
