import type { TabId } from "../types";

interface DashboardSkeletonProps {
  variant?: TabId;
  label?: string;
}

const PILL_WIDTHS = [68, 84, 92, 64];
const METRIC_SKELETONS = [0, 1, 2, 3, 4, 5];
const HOUR_SKELETONS = [0, 1, 2, 3, 4, 5, 6, 7];

export function DashboardSkeleton({
  variant = "overview",
  label = "Syncing live data",
}: DashboardSkeletonProps) {
  if (variant === "models" || variant === "insights") {
    return (
      <div
        className="panel-stack skeleton-panel"
        role="status"
        aria-live="polite"
        aria-label={label}
      >
        <div className="skeleton-status">
          <span className="skeleton-status__dot" aria-hidden="true" />
          <span>{label}</span>
        </div>

        <div className="champ-grid">
          {[0, 1, 2].map((item) => (
            <div key={item} className="skeleton-block-card">
              <span className="skel skel--xs" style={{ width: "38%" }} />
              <span className="skel skel--lg" style={{ width: "76%" }} />
              <span className="skel skel--sm" style={{ width: "54%" }} />
              <div className="skeleton-row">
                <span className="skel skel--sm" style={{ width: "28%" }} />
                <span className="skel skel--sm" style={{ width: "28%" }} />
                <span className="skel skel--sm" style={{ width: "24%" }} />
              </div>
            </div>
          ))}
        </div>

        <div className="skeleton-table">
          {[0, 1, 2, 3, 4].map((row) => (
            <div key={row} className="skeleton-table__row">
              <span className="skel skel--sm" style={{ width: "26%" }} />
              <span className="skel skel--sm" style={{ width: "16%" }} />
              <span className="skel skel--sm" style={{ width: "14%" }} />
              <span className="skel skel--sm" style={{ width: "18%" }} />
            </div>
          ))}
        </div>
      </div>
    );
  }

  if (variant === "drift") {
    return (
      <div
        className="panel-stack skeleton-panel"
        role="status"
        aria-live="polite"
        aria-label={label}
      >
        <div className="skeleton-status">
          <span className="skeleton-status__dot" aria-hidden="true" />
          <span>{label}</span>
        </div>

        <div className="agent-flow">
          {[0, 1, 2, 3].map((step) => (
            <div key={step} className="skeleton-block-card">
              <div className="skeleton-row skeleton-row--between">
                <span className="skel skel--circle" />
                <span className="skel skel--xs" style={{ width: "42%" }} />
              </div>
              <span className="skel skel--md" style={{ width: "64%" }} />
              <span className="skel skel--sm" style={{ width: "92%" }} />
              <span className="skel skel--sm" style={{ width: "70%" }} />
            </div>
          ))}
        </div>

        <div className="skeleton-block-card">
          <span className="skel skel--md" style={{ width: "32%" }} />
          <span className="skel skel--sm" style={{ width: "86%" }} />
          <span className="skel skel--sm" style={{ width: "74%" }} />
        </div>
      </div>
    );
  }

  return (
    <div
      className="panel-stack skeleton-panel"
      role="status"
      aria-live="polite"
      aria-label={label}
    >
      <div className="skeleton-toolbar">
        <div className="skeleton-pills" aria-hidden="true">
          {PILL_WIDTHS.map((width, index) => (
            <span
              key={index}
              className="skel skel--pill"
              style={{ width: `${width}px` }}
            />
          ))}
        </div>
        <div className="skeleton-status">
          <span className="skeleton-status__dot" aria-hidden="true" />
          <span>{label}</span>
        </div>
      </div>

      <div className="skeleton-chart" aria-hidden="true">
        <div className="skeleton-chart__head">
          <div className="skeleton-col">
            <span className="skel skel--lg" style={{ width: "170px" }} />
            <span className="skel skel--xs" style={{ width: "240px" }} />
          </div>
          <span className="skel skel--pill" style={{ width: "110px" }} />
        </div>
        <div className="skeleton-chart__canvas">
          <svg
            className="skeleton-chart__wave"
            viewBox="0 0 720 180"
            preserveAspectRatio="none"
          >
            <path
              d="M 0 128 C 72 118, 120 74, 190 86 C 260 98, 310 54, 388 68 C 466 82, 530 112, 610 92 C 660 80, 692 64, 720 70"
              fill="none"
              stroke="currentColor"
              strokeWidth="2.5"
              strokeLinecap="round"
            />
          </svg>
        </div>
        <div className="skeleton-row">
          <span className="skel skel--xs" style={{ width: "92px" }} />
          <span className="skel skel--xs" style={{ width: "76px" }} />
          <span className="skel skel--xs" style={{ width: "118px" }} />
        </div>
      </div>

      <div className="skeleton-col" aria-hidden="true">
        <span className="skel skel--md" style={{ width: "220px" }} />
        <span className="skel skel--xs" style={{ width: "270px" }} />
      </div>

      <div className="metric-grid" aria-hidden="true">
        {METRIC_SKELETONS.map((item) => (
          <div key={item} className="skeleton-metric-card">
            <div className="skeleton-row skeleton-row--between">
              <span className="skel skel--sm" style={{ width: "44%" }} />
              <span className="skel skel--circle" />
            </div>
            <div className="skeleton-row">
              <span className="skel skel--xl" style={{ width: "72px" }} />
              <span className="skel skel--sm" style={{ width: "42px" }} />
            </div>
            <span className="skel skel--bar" />
            <span className="skel skel--xs" style={{ width: "62%" }} />
          </div>
        ))}
      </div>

      <div className="skeleton-hourly" aria-hidden="true">
        {HOUR_SKELETONS.map((item) => (
          <div key={item} className="skeleton-hour-cell">
            <span className="skel skel--xs" style={{ width: "42px" }} />
            <span className="skel skel--md" style={{ width: "36px" }} />
            <span className="skel skel--xs" style={{ width: "48px" }} />
          </div>
        ))}
      </div>
    </div>
  );
}
