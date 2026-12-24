import { useMemo, useState } from "react";
import { Award, Database, History, Trophy } from "lucide-react";

import type {
  Champion,
  HealthPayload,
  LeaderboardRow,
  ModelsPayload,
} from "../api";
import {
  formatGain,
  formatNumber,
  formatPktDateTime,
  formatUtcTime,
  parseUtc,
  relativeAge,
  safeNumber,
} from "../lib/format";
import { familyLabel } from "../lib/metrics";

interface ModelsPanelProps {
  models: ModelsPayload | null;
  modelsError?: string;
  health: HealthPayload | null;
  healthError?: string;
}

const TARGET_LABELS: Record<string, string> = {
  y_aqi: "AQI (US)",
  y_temp: "Temperature (°C)",
  y_humidity: "Humidity (%)",
  y_uv_index: "UV Index",
  y_wind_speed: "Wind speed (m/s)",
  y_wind_u: "Wind U (m/s)",
  y_wind_v: "Wind V (m/s)",
  y_raining: "Rain occurrence",
  y_rain_wet_mm: "Rain wet (log mm)",
};

function targetLabel(key: string): string {
  return TARGET_LABELS[key] ?? key.replace(/^y_/, "").replace(/_/g, " ");
}

function kpisText(row: {
  kpis_beaten?: string | number;
  kpis_total?: number;
}): string {
  if (row.kpis_beaten === undefined || row.kpis_beaten === null) return "—";
  const beaten = String(row.kpis_beaten);
  if (beaten.includes("/")) return beaten;
  return typeof row.kpis_total === "number"
    ? `${beaten} / ${row.kpis_total}`
    : beaten;
}

function valGainOf(row: LeaderboardRow): string {
  const gain = safeNumber(row.val_rmse_gain_pct);
  return gain === null ? "—" : formatGain(gain);
}

function testGainOf(row: LeaderboardRow): string {
  const gain = safeNumber(row.mean_rmse_gain_pct);
  return gain === null ? "—" : formatGain(gain);
}

function ChampionBadge({
  champion,
  active,
}: {
  champion: Champion;
  active: boolean;
}) {
  const valGain = safeNumber(champion.val_rmse_gain_pct);
  const testGain = safeNumber(champion.mean_rmse_gain_pct);
  return (
    <article className="family-card">
      <div className="family-card__head">
        <span className="kicker">{familyLabel(champion.family)} champion</span>
        {active && <span className="chip chip--dark">Active</span>}
      </div>
      <strong className="family-card__name">{champion.registry_key}</strong>
      <span className="family-card__sub">
        Dataset variant: {champion.dataset_variant ?? "—"}
      </span>
      <dl className="mini-stats">
        <div>
          <dt>Val gain</dt>
          <dd>{valGain === null ? "—" : formatGain(valGain)}</dd>
        </div>
        <div>
          <dt>Test gain</dt>
          <dd>{testGain === null ? "—" : formatGain(testGain)}</dd>
        </div>
        <div>
          <dt>KPIs beaten</dt>
          <dd>{kpisText(champion)}</dd>
        </div>
      </dl>
    </article>
  );
}

export function ModelsPanel({
  models,
  modelsError,
  health,
  healthError,
}: ModelsPanelProps) {
  const [familyFilter, setFamilyFilter] = useState<string>("all");

  const rows = useMemo(() => {
    if (!models) return [];
    const collected: LeaderboardRow[] = [];
    for (const [family, data] of Object.entries(models.families)) {
      for (const row of data.leaderboard ?? []) {
        collected.push({ ...row, family: row.family ?? family });
      }
    }
    return collected.sort(
      (a, b) =>
        (safeNumber(b.mean_rmse_gain_pct) ?? Number.NEGATIVE_INFINITY) -
        (safeNumber(a.mean_rmse_gain_pct) ?? Number.NEGATIVE_INFINITY),
    );
  }, [models]);

  const families = models
    ? Object.keys(models.families).filter((key) => key !== "explain")
    : [];
  const filteredRows =
    familyFilter === "all"
      ? rows
      : rows.filter((row) => row.family === familyFilter);

  const championSources: Array<{
    family: string;
    champion: Champion | null;
  }> = [];
  if (models) {
    for (const [family, data] of Object.entries(models.families)) {
      if (data.champion) championSources.push({ family, champion: data.champion });
    }
  }
  const activeKey =
    models?.active_champion ??
    health?.champion ??
    championSources[0]?.champion?.registry_key ??
    null;
  const activeChampion =
    championSources.find((entry) => entry.champion?.registry_key === activeKey)
      ?.champion ??
    championSources[0]?.champion ??
    null;

  const activeValGain = safeNumber(activeChampion?.val_rmse_gain_pct);
  const activeTestGain = safeNumber(activeChampion?.mean_rmse_gain_pct);
  const perTarget = activeChampion?.per_target_best ?? {};
  const job = health?.job;
  const jobTime = parseUtc(job?.last_run_utc ?? null);

  return (
    <div className="panel-stack">
      {modelsError && (
        <div className="inline-error">
          Model registry unavailable: {modelsError}
        </div>
      )}
      {healthError && (
        <div className="inline-error">Health status unavailable: {healthError}</div>
      )}

      <div className="summary-grid">
        <article className="card champion-summary">
          <div className="card-head">
            <div>
              <span className="kicker">
                <Trophy size={13} aria-hidden="true" /> Active champion
              </span>
              <h2 className="section-title">
                {activeChampion?.registry_key ?? "No champion manifest"}
              </h2>
              <p className="section-sub">
                {activeChampion
                  ? `Family: ${familyLabel(activeChampion.family)} · Dataset: ${activeChampion.dataset_variant ?? "—"}`
                  : "No family champion.json was returned by /api/models."}
              </p>
            </div>
            <span
              className={`chip ${activeChampion ? "chip--dark" : "chip--neutral"}`}
            >
              {activeChampion ? "Deployed" : "Unavailable"}
            </span>
          </div>
          <dl className="stat-strip">
            <div>
              <dt>Validation gain</dt>
              <dd>{activeValGain === null ? "—" : formatGain(activeValGain)}</dd>
            </div>
            <div>
              <dt>Test RMSE gain</dt>
              <dd>{activeTestGain === null ? "—" : formatGain(activeTestGain)}</dd>
            </div>
            <div>
              <dt>KPIs beaten</dt>
              <dd>{activeChampion ? kpisText(activeChampion) : "—"}</dd>
            </div>
            <div>
              <dt>Sanity check</dt>
              <dd>
                {activeChampion
                  ? activeChampion.sanity_pass
                    ? "PASS"
                    : "FAIL"
                  : "—"}
              </dd>
            </div>
          </dl>
        </article>

        <article className="card ops-summary">
          <div className="card-head">
            <div>
              <span className="kicker">
                <Database size={13} aria-hidden="true" /> Operations snapshot
              </span>
              <h2 className="section-title">Pipeline &amp; Service Health</h2>
              <p className="section-sub">
                Real fields from /api/health. In-memory job state resets when
                the Space restarts.
              </p>
            </div>
            <span
              className={`chip ${
                job?.running
                  ? "chip--ok"
                  : job?.last_status === "error"
                    ? "chip--error"
                    : "chip--neutral"
              }`}
            >
              {job?.running
                ? "Running"
                : job?.last_status === "error"
                  ? "Last run failed"
                  : job?.last_status === "ok"
                    ? "Last run OK"
                    : "Idle"}
            </span>
          </div>
          <dl className="stat-strip stat-strip--compact">
            <div>
              <dt>Current job</dt>
              <dd>{job?.current_job ?? (job?.running ? "Running" : "None")}</dd>
            </div>
            <div>
              <dt>Last job</dt>
              <dd>{job?.last_job ?? "No run recorded"}</dd>
            </div>
            <div>
              <dt>Last run</dt>
              <dd>
                {jobTime
                  ? `${formatPktDateTime(jobTime)} · ${relativeAge(jobTime)}`
                  : "No run recorded"}
              </dd>
            </div>
            <div>
              <dt>Last status</dt>
              <dd>{job?.last_status ?? "—"}</dd>
            </div>
          </dl>
          {job?.last_error && (
            <p className="inline-error">Last error: {job.last_error}</p>
          )}
          <p className="note-line">
            Row counts, missing-value rates, observation freshness, and
            ingestion timestamps are not exposed by the current API, so no
            data-quality figures are shown here. Training duration, RMSE
            history, MAE, and R² tables are also not served.
          </p>
        </article>
      </div>

      <div className="family-grid">
        {championSources.length === 0 ? (
          <div className="empty-inline">
            No family champion records are available.
          </div>
        ) : (
          championSources.map(({ family, champion }) =>
            champion ? (
              <ChampionBadge
                key={family}
                champion={champion}
                active={champion.registry_key === activeKey}
              />
            ) : null,
          )
        )}
      </div>

      <article className="card table-card">
        <div className="card-head">
          <div>
            <span className="kicker">
              <Award size={13} aria-hidden="true" /> Leaderboard
            </span>
            <h2 className="section-title">Model Leaderboard</h2>
            <p className="section-sub">
              {rows.length} candidates across {families.length} families ·
              Ranked by test RMSE gain vs persistence
            </p>
          </div>
          <div className="pill-group" role="group" aria-label="Filter by family">
            <button
              type="button"
              className={`pill ${familyFilter === "all" ? "is-active" : ""}`}
              aria-pressed={familyFilter === "all"}
              onClick={() => setFamilyFilter("all")}
            >
              All
            </button>
            {families.map((family) => (
              <button
                key={family}
                type="button"
                className={`pill ${familyFilter === family ? "is-active" : ""}`}
                aria-pressed={familyFilter === family}
                onClick={() => setFamilyFilter(family)}
              >
                {familyLabel(family)}
              </button>
            ))}
          </div>
        </div>

        {filteredRows.length === 0 ? (
          <div className="empty-inline">
            No leaderboard rows are available for this family.
          </div>
        ) : (
          <div className="table-scroll">
            <table>
              <thead>
                <tr>
                  <th scope="col">Model</th>
                  <th scope="col">Family</th>
                  <th scope="col">Dataset</th>
                  <th scope="col">Test RMSE gain</th>
                  <th scope="col">Validation gain</th>
                  <th scope="col">KPIs beaten</th>
                  <th scope="col">Sanity</th>
                </tr>
              </thead>
              <tbody>
                {filteredRows.map((row, index) => (
                  <tr
                    key={`${row.family}-${row.model}-${index}`}
                    className={
                      row.model === activeKey ? "is-highlighted" : undefined
                    }
                  >
                    <td className="mono">
                      {row.model}
                      {row.model === activeKey && (
                        <span className="chip chip--dark chip--tiny">
                          Active
                        </span>
                      )}
                    </td>
                    <td>{familyLabel(row.family)}</td>
                    <td className="text-muted">{row.dataset ?? "—"}</td>
                    <td className="mono">{testGainOf(row)}</td>
                    <td className="mono">{valGainOf(row)}</td>
                    <td className="mono">{kpisText(row)}</td>
                    <td>
                      <span
                        className={`chip ${
                          row.sanity_pass ? "chip--ok" : "chip--error"
                        }`}
                      >
                        {row.sanity_pass ? "PASS" : "FAIL"}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </article>

      <div className="two-col-grid">
        <article className="card table-card">
          <div className="card-head">
            <div>
              <h2 className="section-title">
                Active Champion Per-Target Evaluation
              </h2>
              <p className="section-sub">
                {activeChampion
                  ? `${activeChampion.registry_key} · test RMSE vs persistence`
                  : "No champion evaluation available"}
              </p>
            </div>
          </div>
          {Object.keys(perTarget).length === 0 ? (
            <div className="empty-inline">
              Per-target evaluation rows are not available in the champion
              manifest.
            </div>
          ) : (
            <div className="table-scroll">
              <table>
                <thead>
                  <tr>
                    <th scope="col">Target</th>
                    <th scope="col">Best model</th>
                    <th scope="col">Test RMSE</th>
                    <th scope="col">Persistence RMSE</th>
                    <th scope="col">Improvement</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(perTarget).map(([target, value]) => {
                    const info = (value ?? {}) as Record<string, unknown>;
                    const test = safeNumber(info.test_rmse);
                    const persistence = safeNumber(info.persistence_rmse);
                    const improvement =
                      test !== null && persistence !== null && persistence !== 0
                        ? ((persistence - test) / persistence) * 100
                        : null;
                    return (
                      <tr key={target}>
                        <td>{targetLabel(target)}</td>
                        <td className="mono">
                          {typeof info.model === "string" ? info.model : "—"}
                        </td>
                        <td className="mono">{formatNumber(test, 4)}</td>
                        <td className="mono text-muted">
                          {formatNumber(persistence, 4)}
                        </td>
                        <td className="mono">
                          {improvement === null
                            ? "—"
                            : formatGain(improvement, 1)}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </article>

        <article className="card">
          <div className="card-head">
            <div>
              <span className="kicker">
                <History size={13} aria-hidden="true" /> History
              </span>
              <h2 className="section-title">Training &amp; Pipeline History</h2>
              <p className="section-sub">
                Latest pipeline job reported by /api/health
              </p>
            </div>
          </div>
          {!job || (!job.last_job && !job.running) ? (
            <div className="empty-inline">
              No pipeline job has been recorded since the API started. Run
              history and durations are not persisted by this endpoint.
            </div>
          ) : (
            <dl className="detail-list">
              <div>
                <dt>Status</dt>
                <dd>
                  {job.running
                    ? `Running ${job.current_job ?? "job"}`
                    : job.last_status}
                </dd>
              </div>
              <div>
                <dt>Last job</dt>
                <dd>{job.last_job ?? job.current_job ?? "—"}</dd>
              </div>
              <div>
                <dt>Last run (PKT)</dt>
                <dd>
                  {jobTime
                    ? `${formatPktDateTime(jobTime)} · ${formatUtcTime(jobTime)}`
                    : "—"}
                </dd>
              </div>
              <div>
                <dt>Last error</dt>
                <dd>{job.last_error || "None"}</dd>
              </div>
            </dl>
          )}
          <p className="note-line">
            Training duration and run-by-run promotion history are not exposed
            by the API, so only the live job snapshot is shown.
          </p>
        </article>
      </div>
    </div>
  );
}
