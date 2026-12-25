import { useMemo, useState, type ReactNode } from "react";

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

function PanelSection({
  title,
  subtitle,
  actions,
  children,
  delay = 0,
  className = "",
}: {
  title: string;
  subtitle?: string;
  actions?: ReactNode;
  children: ReactNode;
  delay?: number;
  className?: string;
}) {
  return (
    <section
      className={`models-section ${className}`}
      style={{ animationDelay: `${delay}ms` }}
    >
      <div className="models-section__head">
        <div>
          <h2 className="section-title">{title}</h2>
          {subtitle && <p className="section-sub">{subtitle}</p>}
        </div>
        {actions}
      </div>
      {children}
    </section>
  );
}

function ChampionItem({
  champion,
  active,
  index,
}: {
  champion: Champion;
  active: boolean;
  index: number;
}) {
  const valGain = safeNumber(champion.val_rmse_gain_pct);
  const testGain = safeNumber(champion.mean_rmse_gain_pct);
  return (
    <article
      className={`champ-item ${active ? "is-active" : ""}`}
      style={{ animationDelay: `${120 + index * 70}ms` }}
    >
      <div className="champ-item__head">
        <span className="champ-item__label">
          {familyLabel(champion.family)} champion
        </span>
        {active && (
          <span className="champ-item__active">
            <span className="champ-item__dot" aria-hidden="true" />
            Active
          </span>
        )}
      </div>
      <strong className="champ-item__name">{champion.registry_key}</strong>
      <span className="champ-item__sub">
        Dataset variant: {champion.dataset_variant ?? "—"}
      </span>
      <dl className="champ-item__stats">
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

const FAMILY_ORDER: Record<string, number> = {
  hybrid: 0,
  gbdt: 1,
  deep: 2,
  statistical: 3,
  baseline: 4,
};

function sortFamilies(keys: string[]): string[] {
  return [...keys].sort(
    (a, b) => (FAMILY_ORDER[a] ?? 99) - (FAMILY_ORDER[b] ?? 99) || a.localeCompare(b),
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
    const seen = new Set<string>();
    for (const [family, data] of Object.entries(models.families)) {
      for (const row of data.leaderboard ?? []) {
        const resolvedFam = row.family ?? family;
        const dedupeKey =
          resolvedFam === "reference" ? `ref:${row.model}` : `${resolvedFam}:${row.model}`;
        if (seen.has(dedupeKey)) continue;
        seen.add(dedupeKey);
        collected.push({ ...row, family: resolvedFam });
      }
    }
    return collected.sort(
      (a, b) =>
        (safeNumber(b.mean_rmse_gain_pct) ?? Number.NEGATIVE_INFINITY) -
        (safeNumber(a.mean_rmse_gain_pct) ?? Number.NEGATIVE_INFINITY),
    );
  }, [models]);

  const families = models
    ? sortFamilies(Object.keys(models.families).filter((key) => key !== "explain"))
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
    for (const family of families) {
      const data = models.families[family];
      if (data?.champion) championSources.push({ family, champion: data.champion });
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

  const perTarget = activeChampion?.per_target_best ?? {};
  const job = health?.job;
  const jobTime = parseUtc(job?.last_run_utc ?? null);

  return (
    <div className="panel-stack models-panel">
      {modelsError && (
        <div className="inline-error">
          Model registry unavailable: {modelsError}
        </div>
      )}
      {healthError && (
        <div className="inline-error">Health status unavailable: {healthError}</div>
      )}

      <PanelSection
        title="Family champions"
        subtitle="Best model per family and the currently deployed champion"
        delay={0}
      >
        <div className="champ-grid">
          {championSources.length === 0 ? (
            <div className="empty-inline">
              No family champion records are available.
            </div>
          ) : (
            championSources.map(({ family, champion }, index) =>
              champion ? (
                <ChampionItem
                  key={family}
                  champion={champion}
                  active={champion.registry_key === activeKey}
                  index={index}
                />
              ) : null,
            )
          )}
        </div>
      </PanelSection>

      <PanelSection
        title="Pipeline & Service Health"
        subtitle="Live fields from /api/health"
        delay={80}
        actions={
          <span
            className={`models-status ${
              job?.running
                ? "is-ok"
                : job?.last_status === "error"
                  ? "is-error"
                  : job?.last_status === "ok"
                    ? "is-ok"
                    : ""
            }`}
          >
            <span className="models-status__dot" aria-hidden="true" />
            {job?.running
              ? "Running"
              : job?.last_status === "error"
                ? "Last run failed"
                : job?.last_status === "ok"
                  ? "Last run OK"
                  : "Idle"}
          </span>
        }
      >
        <dl className="models-facts">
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
      </PanelSection>

      <PanelSection
        title="Model Leaderboard"
        subtitle={`${rows.length} candidates across ${families.length} families · ranked by test RMSE gain vs persistence`}
        delay={150}
        actions={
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
        }
      >
        {filteredRows.length === 0 ? (
          <div className="empty-inline">
            No leaderboard rows are available for this family.
          </div>
        ) : (
          <div className="models-table-wrap">
            <table className="models-table">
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
                    style={{ animationDelay: `${Math.min(index, 12) * 24}ms` }}
                  >
                    <td className="mono">
                      {row.model}
                      {row.model === activeKey && (
                        <span className="models-active-tag">
                          <span aria-hidden="true" />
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
                        className={`models-sanity ${
                          row.sanity_pass ? "is-pass" : "is-fail"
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
      </PanelSection>

      <PanelSection
        title="Active Champion Per-Target Evaluation"
        subtitle={
          activeChampion
            ? `${activeChampion.registry_key} · test RMSE vs persistence`
            : "No champion evaluation available"
        }
        delay={220}
      >
        {Object.keys(perTarget).length === 0 ? (
          <div className="empty-inline">
            Per-target evaluation rows are not available in the champion
            manifest.
          </div>
        ) : (
          <div className="models-table-wrap">
            <table className="models-table">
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
                {Object.entries(perTarget).map(([target, value], index) => {
                  const info = (value ?? {}) as Record<string, unknown>;
                  const test = safeNumber(info.test_rmse);
                  const persistence = safeNumber(info.persistence_rmse);
                  const improvement =
                    test !== null && persistence !== null && persistence !== 0
                      ? ((persistence - test) / persistence) * 100
                      : null;
                  return (
                    <tr
                      key={target}
                      style={{
                        animationDelay: `${Math.min(index, 12) * 24}ms`,
                      }}
                    >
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
      </PanelSection>
    </div>
  );
}
