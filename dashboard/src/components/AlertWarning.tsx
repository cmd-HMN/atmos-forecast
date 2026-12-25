import { TriangleAlert } from "lucide-react";

import type { AlertsPayload } from "../api";
import { formatPktTime, parseUtc } from "../lib/format";

const AUDIENCE_LABELS: Record<string, string> = {
  general_public: "General public",
  sensitive_groups: "Sensitive groups",
  outdoor_workers: "Outdoor workers",
};

function audienceLabel(key: string): string {
  return (
    AUDIENCE_LABELS[key] ??
    key.replace(/_/g, " ").replace(/^\w/, (char) => char.toUpperCase())
  );
}

interface AlertWarningProps {
  alerts: AlertsPayload | null;
  timeZone?: string;
}

export function AlertWarning({ alerts, timeZone }: AlertWarningProps) {
  const latestAlert = alerts?.alerts[alerts.alerts.length - 1];
  if (!alerts || alerts.count === 0 || !latestAlert) return null;

  const hazards = latestAlert.hazards ?? [];
  const audienceKeys = Object.keys(latestAlert.audiences ?? {});
  const latestTime = parseUtc(latestAlert.time_utc);

  return (
    <div className="alert-warning">
      <button
        type="button"
        className="alert-warning__button"
        aria-label="Active hazard warning details"
        aria-describedby="alert-warning-tip"
      >
        <TriangleAlert size={17} aria-hidden="true" />
      </button>
      <div className="alert-warning__tooltip" id="alert-warning-tip" role="tooltip">
        <div className="alert-warning__meta">
          <span className="alert-warning__kicker">Active hazard alert</span>
          <span className="chip chip--neutral">
            {latestTime
              ? formatPktTime(latestTime, timeZone)
              : "Time unavailable"}
          </span>
        </div>
        {hazards.length > 0 ? (
          <ul className="alert-warning__list">
            {hazards.map((hazard, index) => (
              <li key={`${hazard.metric}-${index}`}>
                <strong>{hazard.severity}</strong> ·{" "}
                {hazard.metric.toUpperCase()} {hazard.value.toFixed(2)}{" "}
                (threshold {hazard.threshold.toFixed(1)})
              </li>
            ))}
          </ul>
        ) : (
          <strong>{latestAlert.alert_count ?? 0} alert record(s)</strong>
        )}
        <p>
          {audienceKeys.length > 0
            ? `Audiences notified: ${audienceKeys.map(audienceLabel).join(", ")}.`
            : "No audience breakdown was stored with this alert."}
        </p>
      </div>
    </div>
  );
}
