import { useMemo, useState } from "react";
import { BellRing, Check, Copy, Download, Images } from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";

import {
  assetUrl,
  type AlertsPayload,
  type InsightsPayload,
  type ReportPayload,
} from "../api";
import {
  formatPktDateTime,
  formatUtcTime,
  parseUtc,
  prettyFile,
  relativeAge,
} from "../lib/format";

interface BriefingPanelProps {
  report: ReportPayload | null;
  reportError?: string;
  alerts: AlertsPayload | null;
  alertsError?: string;
  insights: InsightsPayload | null;
  insightsError?: string;
}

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

function resolveMarkdownImage(
  src: string | undefined,
  report: ReportPayload,
): string | null {
  if (!src) return null;
  if (src.includes("latest_forecast")) {
    return assetUrl(report.chart_url ?? "/api/report/chart");
  }
  if (/^https?:\/\//i.test(src) || src.startsWith("/")) {
    return assetUrl(src);
  }
  if (src.startsWith("assets/")) return assetUrl(`/${src}`);
  return null;
}

function GalleryImage({ src, label }: { src: string; label: string }) {
  const [failed, setFailed] = useState(false);
  return (
    <figure className="gallery-card">
      {failed ? (
        <div className="gallery-card__missing">Image unavailable</div>
      ) : (
        <img
          src={src}
          alt={label}
          loading="lazy"
          onError={() => setFailed(true)}
        />
      )}
      <figcaption>{label}</figcaption>
    </figure>
  );
}

export function BriefingPanel({
  report,
  reportError,
  alerts,
  alertsError,
  insights,
  insightsError,
}: BriefingPanelProps) {
  const [copied, setCopied] = useState(false);
  const [showAllGallery, setShowAllGallery] = useState(false);

  const markdown = report?.markdown ?? "";
  const latest = report?.latest ?? null;
  const reportTime = parseUtc(latest?.time_utc ?? null);
  const alertTime = parseUtc(alerts?.alerts[alerts.alerts.length - 1]?.time_utc ?? null);

  const gallery = useMemo(() => {
    const items: Array<{ src: string; label: string }> = [];
    const chart = assetUrl(report?.chart_url ?? null);
    if (chart) items.push({ src: chart, label: "24h Forecast Chart (Export)" });
    for (const path of insights?.eda_charts ?? []) {
      const url = assetUrl(path);
      if (url) items.push({ src: url, label: `EDA · ${prettyFile(path)}` });
    }
    for (const path of insights?.model_charts ?? []) {
      const url = assetUrl(path);
      if (url) items.push({ src: url, label: `Model · ${prettyFile(path)}` });
    }
    return items;
  }, [insights, report]);

  const visibleGallery = showAllGallery ? gallery : gallery.slice(0, 9);

  const handleCopy = async () => {
    if (!markdown) return;
    try {
      await navigator.clipboard.writeText(markdown);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  };

  const handleDownload = () => {
    if (!markdown) return;
    const blob = new Blob([markdown], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = "agentweather-briefing.md";
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="panel-stack">
      <article className="card briefing-card">
        <header className="card-head">
          <div>
            <span className="kicker">Briefing</span>
            <h2 className="section-title">Latest Weather Briefing</h2>
            <p className="section-sub">
              {reportTime
                ? `Ledger timestamp: ${formatPktDateTime(reportTime)} (${formatUtcTime(reportTime)}) · ${relativeAge(reportTime)}`
                : "Timestamp unavailable"}
              {latest?.trigger ? ` · Trigger: ${latest.trigger}` : ""}
            </p>
          </div>
          <div className="chip-row">
            {latest?.used_fallback && (
              <span className="chip chip--warn">Template fallback</span>
            )}
            {report && (
              <span className="chip chip--neutral">
                {report.history_count} stored report
                {report.history_count === 1 ? "" : "s"}
              </span>
            )}
          </div>
        </header>

        {reportError ? (
          <div className="state-card state-card--compact">
            <strong>Briefing endpoint unavailable</strong>
            <p>{reportError}</p>
          </div>
        ) : !report || !markdown.trim() ? (
          <div className="state-card state-card--compact">
            <strong>No briefing generated yet</strong>
            <p>
              /api/report returned no stored report markdown. The pipeline will
              populate this after a daily run.
            </p>
          </div>
        ) : (
          <>
            <div className="markdown-body">
              <ReactMarkdown
                remarkPlugins={[remarkGfm]}
                components={{
                  a: (props) => (
                    <a
                      {...props}
                      target="_blank"
                      rel="noreferrer noopener"
                    />
                  ),
                  img: ({ src, alt }) => {
                    const resolved = resolveMarkdownImage(src, report);
                    if (!resolved) return null;
                    return (
                      <img
                        className="markdown-image"
                        src={resolved}
                        alt={alt ?? "Forecast chart"}
                        loading="lazy"
                      />
                    );
                  },
                  table: ({ children }) => (
                    <div className="table-scroll">
                      <table>{children}</table>
                    </div>
                  ),
                }}
              >
                {markdown}
              </ReactMarkdown>
            </div>
            <footer className="card-actions">
              <button
                type="button"
                className="button button--ghost"
                onClick={handleCopy}
              >
                {copied ? (
                  <Check size={15} aria-hidden="true" />
                ) : (
                  <Copy size={15} aria-hidden="true" />
                )}
                {copied ? "Copied" : "Copy markdown"}
              </button>
              <button
                type="button"
                className="button button--ghost"
                onClick={handleDownload}
              >
                <Download size={15} aria-hidden="true" />
                Download .md
              </button>
            </footer>
          </>
        )}
      </article>

      <article className="card alerts-card">
        <header className="card-head">
          <div>
            <span className="kicker">
              <BellRing size={13} aria-hidden="true" /> Hazard alerts
            </span>
            <h2 className="section-title">Active Alerts &amp; Audience Guidance</h2>
            <p className="section-sub">
              Source: /api/alerts · last {alerts?.hours ?? 24}h window
              {alertTime ? ` · latest ${formatPktDateTime(alertTime)}` : ""}
            </p>
          </div>
          {alerts && (
            <span
              className={`chip ${alerts.count > 0 ? "chip--warn" : "chip--neutral"}`}
            >
              {alerts.count} active
            </span>
          )}
        </header>

        {alertsError ? (
          <div className="state-card state-card--compact">
            <strong>Alert feed unavailable</strong>
            <p>{alertsError}</p>
          </div>
        ) : !alerts || alerts.count === 0 ? (
          <div className="empty-inline">
            No active alert records in the last {alerts?.hours ?? 24} hours.
            Older alert guidance remains in the ledger history.
          </div>
        ) : (
          <div className="alert-list">
            {alerts.alerts
              .slice()
              .reverse()
              .map((alert, index) => {
                const time = parseUtc(alert.time_utc ?? null);
                const audienceKeys = Object.keys(alert.audiences ?? {});
                return (
                  <div
                    className="alert-record"
                    key={`${alert.time_utc ?? "alert"}-${index}`}
                  >
                    <div className="alert-record__head">
                      <div>
                        <strong>
                          {(alert.hazards ?? [])
                            .map(
                              (hazard) =>
                                `${hazard.severity} · ${hazard.metric.toUpperCase()} ${hazard.value.toFixed(2)} ≥ ${hazard.threshold.toFixed(1)}`,
                            )
                            .join(" · ") || "Hazard alert"}
                        </strong>
                        <span className="section-sub">
                          {time
                            ? `${formatPktDateTime(time)} (${formatUtcTime(time)})`
                            : "Timestamp unavailable"}
                        </span>
                      </div>
                      <div className="chip-row">
                        {alert.used_fallback && (
                          <span className="chip chip--warn">Fallback</span>
                        )}
                        {audienceKeys.map((key) => (
                          <span className="chip chip--neutral" key={key}>
                            {audienceLabel(key)}
                          </span>
                        ))}
                      </div>
                    </div>
                    {alert.message?.trim() ? (
                      <div className="markdown-body markdown-body--compact">
                        <ReactMarkdown remarkPlugins={[remarkGfm]}>
                          {alert.message}
                        </ReactMarkdown>
                      </div>
                    ) : (
                      <div className="empty-inline">
                        No alert message text was stored for this record.
                      </div>
                    )}
                  </div>
                );
              })}
          </div>
        )}
      </article>

      <article className="card gallery-section">
        <header className="card-head">
          <div>
            <span className="kicker">
              <Images size={13} aria-hidden="true" /> Snapshots
            </span>
            <h2 className="section-title">
              Forecast Chart &amp; EDA / Model Gallery
            </h2>
            <p className="section-sub">
              {gallery.length} chart image{gallery.length === 1 ? "" : "s"} served
              from this backend&apos;s /assets and /api/report/chart
            </p>
          </div>
          {insightsError && (
            <span className="chip chip--error">Insights unavailable</span>
          )}
        </header>

        {gallery.length === 0 ? (
          <div className="empty-inline">
            {insightsError
              ? `Gallery could not be loaded: ${insightsError}`
              : "No chart images are available from this backend yet."}
          </div>
        ) : (
          <>
            <div className="gallery-grid">
              {visibleGallery.map((item) => (
                <GalleryImage
                  key={item.src}
                  src={item.src}
                  label={item.label}
                />
              ))}
            </div>
            {gallery.length > 9 && (
              <div className="card-actions">
                <button
                  type="button"
                  className="button button--ghost"
                  onClick={() => setShowAllGallery((value) => !value)}
                >
                  {showAllGallery
                    ? "Show fewer charts"
                    : `Show all ${gallery.length} charts`}
                </button>
              </div>
            )}
          </>
        )}
      </article>
    </div>
  );
}
