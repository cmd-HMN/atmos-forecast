import { useMemo } from "react";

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
import { familyLabel } from "../lib/metrics";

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
  const failedCalls = (drift?.failed_agent_calls ?? []).filter(
    (call) =>
      call.status !== "fallback" && !(call.provider ?? "").endsWith(":fallback"),
  );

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
        detail: `Trigger: ${report.latest.trigger ?? "unknown"} · alerts: ${
          report.latest.alert_count ?? 0
        }`,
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
        }`,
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
        event: `${forecast?.count ?? 0} hourly rows · ${familyLabel(forecast?.family ?? "auto")} family`,
        detail: `Model: ${latestForecast.model_key ?? forecast?.champion?.registry_key ?? "—"} · Drift policy: adaptive Hybrid vs single-model`,
      });
    }
    return entries.sort((a, b) => timeSortValue(b) - timeSortValue(a));
  }, [alerts, driftEvents, forecast, report]);

  const uniqueMetrics = new Set(driftEvents.map((event) => event.metric)).size;
  const modelDriftEvents = driftEvents.filter(
    (event) => event.drift_type === "model_drift",
  );
  const maxModelDriftScore = modelDriftEvents.reduce(
    (acc, ev) => Math.max(acc, Number(ev.score ?? 0)),
    0,
  );
  const driftSeverity =
    modelDriftEvents.length >= 2 || maxModelDriftScore >= 1.6
      ? "High"
      : modelDriftEvents.length > 0
        ? "Moderate"
        : "Normal";
  const activeModelKey =
    forecast?.champion?.registry_key ?? forecast?.latest?.model_key ?? "—";
  const activeFamilyName = familyLabel(forecast?.family ?? "auto");

  return (
    <div className="panel-stack models-panel agents-panel">
      {driftError && (
        <div className="inline-error">Drift endpoint unavailable: {driftError}</div>
      )}

      <section className="models-section">
        <div className="models-section__head">
          <div>
            <h2 className="section-title">Drift &amp; Failure Snapshot</h2>
            <p className="section-sub">
              Latest drift events and agent health from /api/drift
            </p>
          </div>
          <span
            className={`models-status ${
              driftEvents.length > 0 || failedCalls.length > 0
                ? "is-error"
                : "is-ok"
            }`}
          >
            <span className="models-status__dot" aria-hidden="true" />
            {driftEvents.length > 0 || failedCalls.length > 0
              ? "Attention"
              : "Clear"}
          </span>
        </div>

        <dl className="models-facts">
          <div>
            <dt>Drift events</dt>
            <dd>{drift ? drift.drift_count : "—"}</dd>
          </div>
          <div>
            <dt>Affected targets</dt>
            <dd>{drift ? uniqueMetrics : "—"}</dd>
          </div>
          <div>
            <dt>Failed agent calls</dt>
            <dd>{drift ? failedCalls.length : "—"}</dd>
          </div>
          <div>
            <dt>Latest drift event</dt>
            <dd>
              {latestEventTime ? relativeAge(latestEventTime) : "None recorded"}
            </dd>
          </div>
        </dl>

        {latestEvent ? (
          <div className="agent-latest">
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
      </section>

      <section className="models-section">
        <div className="models-section__head">
          <div>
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
          <ul className="action-list action-list--inline">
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

        <p className="agent-note">
          Active hazard alerts:{" "}
          <strong>
            {alerts
              ? `${alerts.count} record(s) in the last ${alerts.hours}h`
              : "Alert feed unavailable"}
          </strong>
          {" · "}Active model:{" "}
          <strong className="mono">{activeModelKey}</strong> ({activeFamilyName})
          {" · "}Model drift severity: <strong>{driftSeverity}</strong>
          {" · "}Policy:{" "}
          <strong>
            {driftSeverity === "High"
              ? "Adaptive Hybrid (K=4 / CPU-5) vs best single model"
              : "Two-tier tabular + GBDT + Hybrid K=4"}
          </strong>
        </p>
      </section>

      <section className="models-section">
        <div className="models-section__head">
          <div>
            <h2 className="section-title">Failed Agent Calls</h2>
            <p className="section-sub">
              Non-OK agent calls returned by /api/drift · up to 50 records
            </p>
          </div>
          <span
            className={`models-status ${failedCalls.length > 0 ? "is-error" : "is-ok"}`}
          >
            <span className="models-status__dot" aria-hidden="true" />
            {failedCalls.length} record{failedCalls.length === 1 ? "" : "s"}
          </span>
        </div>

        {failedCalls.length === 0 ? (
          <div className="empty-inline">
            No failed agent calls were returned.
          </div>
        ) : (
          <div className="models-table-wrap">
            <table className="models-table">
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
                          <span className="models-sanity is-fail">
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
      </section>

      <section className="models-section">
        <div className="models-section__head">
          <div>
            <h2 className="section-title">Ledger Audit Trail</h2>
            <p className="section-sub">
              Combined timeline of stored report, active alerts, drift events,
              and forecast issue metadata
            </p>
          </div>
          <span className="models-status">
            <span className="models-status__dot" aria-hidden="true" />
            {auditEntries.length} entr{auditEntries.length === 1 ? "y" : "ies"}
          </span>
        </div>

        {auditEntries.length === 0 ? (
          <div className="empty-inline">
            No audit events are available from the current endpoints.
          </div>
        ) : (
          <div className="models-table-wrap">
            <table className="models-table">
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
                {auditEntries.slice(0, 20).map((entry, index) => (
                  <tr
                    key={entry.key}
                    style={{ animationDelay: `${Math.min(index, 12) * 24}ms` }}
                  >
                    <td className="mono">
                      {entry.time ? formatPktDateTime(entry.time) : "—"}
                    </td>
                    <td className="mono text-muted">
                      {entry.time ? formatUtcTime(entry.time) : "—"}
                    </td>
                    <td>
                      <span
                        className={`models-audit-tag models-audit-tag--${entry.source.toLowerCase()}`}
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
      </section>
    </div>
  );
}
