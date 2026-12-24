import { useMemo, useState } from "react";
import { Braces, GitCompareArrows, Info, SlidersHorizontal } from "lucide-react";

import type { HealthPayload, InsightsPayload } from "../api";
import { formatNumber, prettyFeature } from "../lib/format";

interface ExplainPanelProps {
  insights: InsightsPayload | null;
  insightsError?: string;
  health: HealthPayload | null;
}

function HorizontalBars({
  rows,
}: {
  rows: Array<{ feature: string; value: number }>;
}) {
  const max = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-9);
  return (
    <div className="bar-list">
      {rows.map((row) => (
        <div className="bar-row" key={row.feature}>
          <div className="bar-row__head">
            <span title={row.feature}>{prettyFeature(row.feature)}</span>
            <span className="mono">{formatNumber(row.value, 4)}</span>
          </div>
          <div className="bar-row__track">
            <div
              className="bar-row__fill"
              style={{
                width: `${Math.max(2, (Math.abs(row.value) / max) * 100).toFixed(2)}%`,
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}

function SignedBars({
  rows,
}: {
  rows: Array<{ feature: string; value: number }>;
}) {
  const max = Math.max(...rows.map((row) => Math.abs(row.value)), 1e-9);
  return (
    <div className="bar-list">
      {rows.map((row) => {
        const width = Math.max(2, (Math.abs(row.value) / max) * 50);
        const positive = row.value >= 0;
        return (
          <div className="bar-row" key={row.feature}>
            <div className="bar-row__head">
              <span title={row.feature}>{prettyFeature(row.feature)}</span>
              <span className="mono">
                {row.value > 0 ? "+" : ""}
                {formatNumber(row.value, 4)}
              </span>
            </div>
            <div className="signed-track" aria-hidden="true">
              <span className="signed-track__axis" />
              <span
                className={`signed-track__bar ${positive ? "is-positive" : "is-negative"}`}
                style={
                  positive
                    ? { left: "50%", width: `${width.toFixed(2)}%` }
                    : { right: "50%", width: `${width.toFixed(2)}%` }
                }
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}

export function ExplainPanel({
  insights,
  insightsError,
  health,
}: ExplainPanelProps) {
  const shap = insights?.shap ?? null;
  const lime = insights?.lime ?? null;

  const targetKeys = useMemo(() => {
    const keys = new Set<string>([
      ...Object.keys(shap?.targets ?? {}),
      ...Object.keys(lime?.targets ?? {}),
    ]);
    return [...keys];
  }, [shap, lime]);

  const [selectedTarget, setSelectedTarget] = useState<string>("");
  const activeTarget =
    selectedTarget && targetKeys.includes(selectedTarget)
      ? selectedTarget
      : (targetKeys[0] ?? "");

  const shapTarget = shap?.targets?.[activeTarget] ?? null;
  const limeTarget = lime?.targets?.[activeTarget] ?? null;
  const agreement =
    lime?.agreement?.find((entry) => entry.target === activeTarget) ?? null;

  const artifactModel = shap?.model_key ?? lime?.model_key ?? null;
  const activeChampion = health?.champion ?? null;
  const mismatch =
    artifactModel && activeChampion && artifactModel !== activeChampion;

  const globalRows = (shapTarget?.global_top ?? []).slice(0, 8).map((row) => ({
    feature: row.feature,
    value: row.mean_abs_shap,
  }));
  const localShapRows = (shapTarget?.local_top ?? []).slice(0, 8).map((row) => ({
    feature: row.feature,
    value: row.shap_value,
  }));
  const localLimeRows = (limeTarget?.local_top ?? []).slice(0, 8).map((row) => ({
    feature: row.feature,
    value: row.weight,
  }));

  const titledTarget = shapTarget?.title ?? limeTarget?.title ?? activeTarget;

  return (
    <div className="panel-stack">
      {insightsError && (
        <div className="inline-error">Insights endpoint unavailable: {insightsError}</div>
      )}

      <section className="card explain-header">
        <div>
          <span className="kicker">
            <SlidersHorizontal size={13} aria-hidden="true" /> Explainability
          </span>
          <h2 className="section-title">Explainability Suite</h2>
          <p className="section-sub">
            {artifactModel
              ? `Artifact model: ${artifactModel} · variant: ${shap?.dataset_variant ?? lime?.dataset_variant ?? "—"}`
              : "No SHAP or LIME artifact has been generated."}
          </p>
        </div>
        {agreement && (
          <span className="chip chip--neutral">
            SHAP / LIME overlap: {formatNumber(agreement.overlap_pct, 1)}% (
            {agreement.overlap_count} / {agreement.top_k} features)
          </span>
        )}
      </section>

      {mismatch && (
        <div className="notice notice--info" role="note">
          <Info size={16} aria-hidden="true" />
          <span>
            Explanation artifacts describe <strong>{artifactModel}</strong>, not
            the active champion <strong>{activeChampion}</strong>. The backend
            only stores explanations for the linear statistical estimator, so
            these values should not be read as explanations of the champion.
          </span>
        </div>
      )}

      {!shap && !lime ? (
        <div className="state-card">
          <strong>No explainability artifacts available</strong>
          <p>
            /api/insights returned neither SHAP nor LIME data. Run the
            explainability stage to populate models/explain.
          </p>
        </div>
      ) : (
        <>
          <div className="target-tabs" role="group" aria-label="Explanation target">
            {targetKeys.map((key) => (
              <button
                key={key}
                type="button"
                className={`pill ${activeTarget === key ? "is-active" : ""}`}
                aria-pressed={activeTarget === key}
                onClick={() => setSelectedTarget(key)}
              >
                {key.replace(/^y_/, "")}
              </button>
            ))}
          </div>

          <div className="explain-grid">
            <article className="card explain-card">
              <div className="card-head">
                <div>
                  <h3 className="section-title">SHAP Global Importance</h3>
                  <p className="section-sub">
                    Mean |SHAP| · {titledTarget}
                    {shapTarget?.estimator_key
                      ? ` · estimator ${shapTarget.estimator_key}`
                      : ""}
                  </p>
                </div>
                {shapTarget?.explainer && (
                  <span className="chip chip--neutral">{shapTarget.explainer}</span>
                )}
              </div>
              {globalRows.length > 0 ? (
                <HorizontalBars rows={globalRows} />
              ) : (
                <div className="empty-inline">
                  No global SHAP rows for this target.
                </div>
              )}
            </article>

            <article className="card explain-card">
              <div className="card-head">
                <div>
                  <h3 className="section-title">Local SHAP (Latest Prediction)</h3>
                  <p className="section-sub">
                    Signed contribution · {titledTarget}
                  </p>
                </div>
              </div>
              {localShapRows.length > 0 ? (
                <SignedBars rows={localShapRows} />
              ) : (
                <div className="empty-inline">
                  No local SHAP rows for this target.{" "}
                  {!shap ? "SHAP endpoint data is missing." : ""}
                </div>
              )}
            </article>

            <article className="card explain-card">
              <div className="card-head">
                <div>
                  <h3 className="section-title">LIME Local Explanation</h3>
                  <p className="section-sub">
                    Signed linear weights · {titledTarget}
                  </p>
                </div>
              </div>
              {localLimeRows.length > 0 ? (
                <SignedBars rows={localLimeRows} />
              ) : (
                <div className="empty-inline">
                  No LIME rows are available for this target.
                </div>
              )}
            </article>

            <article className="card explain-card">
              <div className="card-head">
                <div>
                  <span className="kicker">
                    <GitCompareArrows size={13} aria-hidden="true" /> Agreement
                  </span>
                  <h3 className="section-title">SHAP vs LIME Agreement</h3>
                  <p className="section-sub">
                    Top-k feature overlap per target from the stored LIME
                    artifact
                  </p>
                </div>
                {lime?.model_key && (
                  <span className="chip chip--neutral">
                    <Braces size={12} aria-hidden="true" /> {lime.model_key}
                  </span>
                )}
              </div>
              {(lime?.agreement ?? []).length > 0 ? (
                <div className="agreement-list">
                  {lime?.agreement?.map((entry) => (
                    <button
                      type="button"
                      key={entry.target}
                      className={`agreement-row ${
                        entry.target === activeTarget ? "is-active" : ""
                      }`}
                      onClick={() => setSelectedTarget(entry.target)}
                    >
                      <span className="agreement-row__title">
                        {entry.title ?? entry.target}
                      </span>
                      <span className="agreement-row__bar" aria-hidden="true">
                        <span
                          style={{
                            width: `${Math.min(100, Math.max(0, entry.overlap_pct)).toFixed(1)}%`,
                          }}
                        />
                      </span>
                      <span className="mono">
                        {formatNumber(entry.overlap_pct, 1)}% ·{" "}
                        {entry.overlap_count}/{entry.top_k}
                      </span>
                    </button>
                  ))}
                </div>
              ) : (
                <div className="empty-inline">
                  No SHAP/LIME overlap records were stored.
                </div>
              )}
            </article>
          </div>
        </>
      )}
    </div>
  );
}
