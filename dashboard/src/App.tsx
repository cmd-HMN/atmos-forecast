import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  CloudOff,
  History,
  MapPin,
  RefreshCw,
  WifiOff,
} from "lucide-react";

import {
  api,
  errorMessage,
  type ForecastPayload,
  type ForecastPoint,
  type ModelFamily,
} from "./api";
import {
  formatPktDateTime,
  formatPktTime,
  hoursSince,
  parseUtc,
  relativeAge,
} from "./lib/format";
import {
  fetchLiveWeather,
  isLahoreLocation,
  LAHORE_LOCATION,
  type LocationOption,
} from "./lib/location";
import {
  DEFAULT_UNITS,
  METRIC_IDS,
  type MetricId,
  type UnitKey,
  type UnitSettings,
  type UnitValue,
} from "./lib/metrics";
import type {
  DashboardSnapshot,
  EngineStatus,
  SnapshotErrors,
  SnapshotKey,
  TabId,
} from "./types";
import { AlertWarning } from "./components/AlertWarning";
import { BriefingPanel } from "./components/BriefingPanel";
import { DriftPanel } from "./components/DriftPanel";
import { ExplainPanel } from "./components/ExplainPanel";
import { ModelsPanel } from "./components/ModelsPanel";
import { OverviewPanel } from "./components/OverviewPanel";
import { Sidebar } from "./components/Sidebar";

const TABS: Array<{ id: TabId; label: string }> = [
  { id: "overview", label: "Overview & Forecast" },
  { id: "briefing", label: "Briefing & Gallery" },
  { id: "models", label: "Models & Metrics" },
  { id: "explain", label: "SHAP & LIME" },
  { id: "drift", label: "Drift, Agents & Audit" },
];

const ENDPOINT_LABELS: Record<SnapshotKey, string> = {
  health: "Health",
  forecast: "Forecast",
  models: "Models",
  report: "Report",
  alerts: "Alerts",
  drift: "Drift",
  insights: "Insights",
};

const EMPTY_SNAPSHOT: DashboardSnapshot = {
  health: null,
  forecast: null,
  models: null,
  report: null,
  alerts: null,
  drift: null,
  insights: null,
};

const STALE_AFTER_HOURS = 6;

function hasPredictions(point: ForecastPayload["hourly"][number] | undefined): boolean {
  return Boolean(point && Object.keys(point.predictions ?? {}).length > 0);
}

export default function App() {
  const [snapshot, setSnapshot] = useState<DashboardSnapshot>(EMPTY_SNAPSHOT);
  const [errors, setErrors] = useState<SnapshotErrors>({});
  const [loading, setLoading] = useState(true);
  const [refreshing, setRefreshing] = useState(false);
  const [loadedOnce, setLoadedOnce] = useState(false);
  const [latencyMs, setLatencyMs] = useState<number | null>(null);
  const [lastSyncedAt, setLastSyncedAt] = useState<Date | null>(null);

  const [tab, setTab] = useState<TabId>("overview");
  const [selectedMetric, setSelectedMetric] = useState<MetricId>("aqi");
  const [units, setUnits] = useState<UnitSettings>(DEFAULT_UNITS);
  const handleUnitChange = (key: UnitKey, value: UnitValue) => {
    setUnits((current) => ({ ...current, [key]: value }));
  };
  const [family, setFamily] = useState<ModelFamily>("auto");
  const [familyForecast, setFamilyForecast] = useState<ForecastPayload | null>(null);
  const [familyLoading, setFamilyLoading] = useState(false);
  const [familyError, setFamilyError] = useState<string | null>(null);

  const [location, setLocation] = useState<LocationOption>(LAHORE_LOCATION);
  const [locationForecast, setLocationForecast] =
    useState<ForecastPayload | null>(null);
  const [locationLoading, setLocationLoading] = useState(false);
  const [locationError, setLocationError] = useState<string | null>(null);
  const [liveSyncedAt, setLiveSyncedAt] = useState<Date | null>(null);
  const [chartActuals, setChartActuals] = useState<{
    hourly: ForecastPoint[];
    current: ForecastPoint | null;
  }>({ hourly: [], current: null });

  const familyRef = useRef<ModelFamily>("auto");
  const familyRequestId = useRef(0);
  const liveRequestId = useRef(0);

  const loadLocationWeather = useCallback(async (target: LocationOption) => {
    const requestId = ++liveRequestId.current;
    const trained = isLahoreLocation(target);
    setChartActuals({ hourly: [], current: null });
    if (trained) {
      setLocationForecast(null);
      setLocationLoading(false);
      setLocationError(null);
      setLiveSyncedAt(null);
    } else {
      setLocationLoading(true);
      setLocationError(null);
      setLocationForecast(null);
    }
    try {
      const data = await fetchLiveWeather(target);
      if (requestId !== liveRequestId.current) return;
      setChartActuals({ hourly: data.actualHourly, current: data.current });
      if (!trained) {
        setLocationForecast(data.forecast);
        setLiveSyncedAt(new Date());
      }
    } catch (error) {
      if (requestId !== liveRequestId.current) return;
      if (!trained) setLocationError(errorMessage(error));
    } finally {
      if (requestId === liveRequestId.current) {
        setLocationLoading(false);
      }
    }
  }, []);

  const handleLocationSelect = (next: LocationOption) => {
    setLocation(next);
    void loadLocationWeather(next);
  };

  const fetchFamily = useCallback(async (next: ModelFamily) => {
    const requestId = ++familyRequestId.current;
    if (next === "auto") {
      setFamilyForecast(null);
      setFamilyError(null);
      setFamilyLoading(false);
      return;
    }
    setFamilyLoading(true);
    setFamilyError(null);
    setFamilyForecast(null);
    try {
      const data = await api.forecast(next);
      if (requestId !== familyRequestId.current) return;
      setFamilyForecast(data);
    } catch (error) {
      if (requestId !== familyRequestId.current) return;
      setFamilyError(errorMessage(error));
    } finally {
      if (requestId === familyRequestId.current) {
        setFamilyLoading(false);
      }
    }
  }, []);

  const loadAll = useCallback(
    async (signal?: AbortSignal, mode: "initial" | "refresh" = "refresh") => {
      if (mode === "initial") setLoading(true);
      else setRefreshing(true);

      const healthStarted = performance.now();
      const healthPromise = api.health(signal).then((value) => {
        if (!signal?.aborted) {
          setLatencyMs(performance.now() - healthStarted);
        }
        return value;
      });

      const keys: SnapshotKey[] = [
        "health",
        "forecast",
        "models",
        "report",
        "alerts",
        "drift",
        "insights",
      ];
      const results = await Promise.allSettled([
        healthPromise,
        api.forecast("auto", signal),
        api.models(signal),
        api.report(signal),
        api.alerts(signal),
        api.drift(signal),
        api.insights(signal),
      ]);

      if (signal?.aborted) return;

      const succeeded: Partial<DashboardSnapshot> = {};
      const nextErrors: SnapshotErrors = {};
      results.forEach((result, index) => {
        const key = keys[index];
        if (result.status === "fulfilled") {
          (succeeded as Record<string, unknown>)[key] = result.value;
        } else {
          nextErrors[key] = errorMessage(result.reason);
        }
      });

      setSnapshot((previous) => ({ ...previous, ...succeeded }));
      setErrors(nextErrors);
      setLastSyncedAt(new Date());
      setLoading(false);
      setRefreshing(false);
      setLoadedOnce(true);
    },
    [],
  );

  useEffect(() => {
    const controller = new AbortController();
    void loadAll(controller.signal, "initial");
    return () => controller.abort();
  }, [loadAll]);

  useEffect(() => {
    void loadLocationWeather(LAHORE_LOCATION);
  }, [loadLocationWeather]);

  const handleRefresh = () => {
    void loadAll(undefined, "refresh");
    if (familyRef.current !== "auto") {
      void fetchFamily(familyRef.current);
    }
    void loadLocationWeather(location);
  };

  const handleFamilyChange = (next: ModelFamily) => {
    familyRef.current = next;
    setFamily(next);
    void fetchFamily(next);
  };

  const isTrainedLocation = isLahoreLocation(location);
  const baseHourly = useMemo(
    () => (snapshot.forecast?.hourly ?? []).filter(hasPredictions),
    [snapshot.forecast],
  );
  const trainedForecast =
    family === "auto" ? snapshot.forecast : (familyForecast ?? snapshot.forecast);
  const displayedForecast = isTrainedLocation
    ? trainedForecast
    : locationForecast;
  const activeHourly = useMemo(
    () => (displayedForecast?.hourly ?? []).filter(hasPredictions),
    [displayedForecast],
  );
  const latestForecastDate = useMemo(() => {
    const last = activeHourly[activeHourly.length - 1];
    return parseUtc(last?.forecast_time_utc ?? last?.issue_time_utc ?? null);
  }, [activeHourly]);
  const forecastAgeHours = hoursSince(latestForecastDate);
  const isStale =
    forecastAgeHours !== null && forecastAgeHours > STALE_AFTER_HOURS;

  const engine: EngineStatus = useMemo(() => {
    if (loading && !snapshot.health && !snapshot.forecast && !loadedOnce) {
      return "waking";
    }
    if (!snapshot.health) return "offline";
    if (baseHourly.length === 0) return "empty";
    if (isStale) return "stale";
    return "live";
  }, [baseHourly.length, isStale, loading, loadedOnce, snapshot.forecast, snapshot.health]);

  const ageText = latestForecastDate ? relativeAge(latestForecastDate) : "—";
  const activeSyncedAt = isTrainedLocation ? lastSyncedAt : liveSyncedAt;

  const errorEntries = (Object.entries(errors) as Array<[SnapshotKey, string]>).filter(
    ([, message]) => Boolean(message),
  );
  const nonHealthErrors = errorEntries.filter(([key]) => key !== "health");
  const lastPointerMoveRef = useRef(0);
  const lastMetricChangeRef = useRef(Date.now());
  const userPickedMetricRef = useRef(false);

  useEffect(() => {
    const handlePointerMove = () => {
      lastPointerMoveRef.current = Date.now();
    };
    window.addEventListener("pointermove", handlePointerMove, { passive: true });
    return () => window.removeEventListener("pointermove", handlePointerMove);
  }, []);

  useEffect(() => {
    const timer = window.setInterval(() => {
      if (userPickedMetricRef.current) return;
      if (document.visibilityState !== "visible") return;
      const now = Date.now();
      if (now - lastPointerMoveRef.current < 2500) return;
      if (now - lastMetricChangeRef.current < 5000) return;
      lastMetricChangeRef.current = now;
      setSelectedMetric((current) => {
        const index = METRIC_IDS.indexOf(current);
        return METRIC_IDS[(index + 1) % METRIC_IDS.length];
      });
    }, 500);
    return () => window.clearInterval(timer);
  }, []);

  const cycleMetric = (direction: -1 | 1) => {
    const index = METRIC_IDS.indexOf(selectedMetric);
    const next = (index + direction + METRIC_IDS.length) % METRIC_IDS.length;
    userPickedMetricRef.current = true;
    lastMetricChangeRef.current = Date.now();
    setSelectedMetric(METRIC_IDS[next]);
  };

  const handleSelectMetric = (metric: MetricId) => {
    userPickedMetricRef.current = true;
    lastMetricChangeRef.current = Date.now();
    setSelectedMetric(metric);
  };

  const handleTabKeyDown = (
    event: React.KeyboardEvent<HTMLDivElement>,
  ) => {
    if (event.key !== "ArrowRight" && event.key !== "ArrowLeft") return;
    event.preventDefault();
    const current = TABS.findIndex((item) => item.id === tab);
    const delta = event.key === "ArrowRight" ? 1 : -1;
    const next = TABS[(current + delta + TABS.length) % TABS.length];
    setTab(next.id);
    window.requestAnimationFrame(() => {
      document.getElementById(`tab-${next.id}`)?.focus();
    });
  };

  const initialLoading = loading && !loadedOnce;

  return (
    <div className="app-shell">
      <Sidebar
        engine={engine}
        latencyMs={latencyMs}
        ageText={ageText}
        health={snapshot.health}
        models={snapshot.models}
        selectedMetric={selectedMetric}
        onCycleMetric={cycleMetric}
        units={units}
        onUnitChange={handleUnitChange}
        forecast={isTrainedLocation ? snapshot.forecast : locationForecast}
        location={location}
        onSelectLocation={handleLocationSelect}
        timeZone={location.timezone}
      />

      <main className="main">
        <header className="topbar topbar--minimal">
          <div
            className="tabs"
            role="tablist"
            aria-label="Dashboard sections"
            onKeyDown={handleTabKeyDown}
          >
            {TABS.map((item) => (
              <button
                key={item.id}
                id={`tab-${item.id}`}
                type="button"
                role="tab"
                aria-selected={tab === item.id}
                aria-controls={`panel-${item.id}`}
                tabIndex={tab === item.id ? 0 : -1}
                className={`tab ${tab === item.id ? "is-active" : ""}`}
                onClick={() => setTab(item.id)}
              >
                {item.label}
              </button>
            ))}
          </div>

          <div className="topbar__controls">
            <AlertWarning
              alerts={isTrainedLocation ? snapshot.alerts : null}
              timeZone={location.timezone}
            />
            <div className="refresh-wrap">
              <button
                type="button"
                className="button button--primary"
                onClick={handleRefresh}
                disabled={refreshing}
                aria-label="Refresh all dashboard data"
                aria-describedby="refresh-status-tip"
              >
                <RefreshCw
                  size={16}
                  className={refreshing ? "spin" : undefined}
                  aria-hidden="true"
                />
                {refreshing ? "Refreshing…" : "Refresh"}
              </button>
              <div
                className="refresh-tooltip"
                id="refresh-status-tip"
                role="tooltip"
              >
                <span>
                  {activeSyncedAt
                    ? `Last synced ${formatPktTime(activeSyncedAt, location.timezone)}`
                    : "Not synced yet"}
                </span>
                {latestForecastDate && (
                  <span>
                    Latest forecast target{" "}
                    {formatPktDateTime(latestForecastDate, location.timezone)} ·{" "}
                    {ageText}
                  </span>
                )}
              </div>
            </div>
          </div>
        </header>

        {!isTrainedLocation && (
          <div className="banner banner--neutral" role="status">
            <MapPin size={18} aria-hidden="true" />
            <div>
              <strong>
                Live forecast for {location.name}
                {location.countryCode ? `, ${location.countryCode}` : ""}
              </strong>
              <p>
                The ML model is trained only for Lahore, PK. This location uses
                live Open-Meteo weather and air-quality forecast data. Alerts,
                model metrics, drift, and reports remain Lahore-specific.
              </p>
            </div>
          </div>
        )}

        {engine === "offline" && loadedOnce && (
          <div className="banner banner--error" role="alert">
            <WifiOff size={18} aria-hidden="true" />
            <div>
              <strong>ML backend unreachable</strong>
              <p>
                /api/health did not respond
                {errors.health ? ` (${errors.health})` : ""}. Panels that still
                render are using data returned by other endpoints; no live
                status is being claimed.
              </p>
            </div>
          </div>
        )}

        {isTrainedLocation && engine === "stale" && (
          <div className="banner banner--warn" role="status">
            <History size={18} aria-hidden="true" />
            <div>
              <strong>Forecast data is stale</strong>
              <p>
                The newest stored hourly target is{" "}
                {formatPktDateTime(latestForecastDate)} ({ageText}). These are
                the latest ledger predictions, not a current forecast. Refresh
                after the next pipeline run.
              </p>
            </div>
          </div>
        )}

        {isTrainedLocation && engine === "empty" && (
          <div className="banner banner--warn" role="status">
            <CloudOff size={18} aria-hidden="true" />
            <div>
              <strong>Backend online, but no forecast rows were returned</strong>
              <p>
                /api/forecast returned {snapshot.forecast?.count ?? 0} rows.
                Forecast cards and charts remain empty until the pipeline
                writes predictions.
              </p>
            </div>
          </div>
        )}

        {nonHealthErrors.length > 0 && loadedOnce && (
          <div className="banner banner--neutral" role="status">
            <AlertTriangle size={18} aria-hidden="true" />
            <div>
              <strong>
                Some dashboard endpoints did not return fresh data
              </strong>
              <p>
                {nonHealthErrors
                  .map(
                    ([key, message]) =>
                      `${ENDPOINT_LABELS[key]}: ${message}`,
                  )
                  .join(" · ")}
              </p>
            </div>
          </div>
        )}

        <section
          id={`panel-${tab}`}
          role="tabpanel"
          aria-labelledby={`tab-${tab}`}
          tabIndex={0}
          className="tab-panel"
        >
          {initialLoading ? (
            <div className="state-card state-card--loading">
              <RefreshCw size={20} className="spin" aria-hidden="true" />
              <div>
                <strong>Connecting to the ML backend</strong>
                <p>
                  Loading health, forecast, models, briefing, alerts, drift,
                  and explainability endpoints in parallel.
                </p>
              </div>
            </div>
          ) : tab === "overview" ? (
            <OverviewPanel
              forecast={displayedForecast}
              family={family}
              onFamilyChange={handleFamilyChange}
              familyLoading={familyLoading}
              familyError={familyError}
              selectedMetric={selectedMetric}
              onSelectMetric={handleSelectMetric}
              units={units}
              loading={isTrainedLocation ? initialLoading : locationLoading}
              live={!isTrainedLocation}
              timeZone={location.timezone}
              forecastError={isTrainedLocation ? null : locationError}
              actualHourly={chartActuals.hourly}
              currentPoint={chartActuals.current}
            />
          ) : tab === "briefing" ? (
            <BriefingPanel
              report={snapshot.report}
              reportError={errors.report}
              alerts={snapshot.alerts}
              alertsError={errors.alerts}
              insights={snapshot.insights}
              insightsError={errors.insights}
            />
          ) : tab === "models" ? (
            <ModelsPanel
              models={snapshot.models}
              modelsError={errors.models}
              health={snapshot.health}
              healthError={errors.health}
            />
          ) : tab === "explain" ? (
            <ExplainPanel
              insights={snapshot.insights}
              insightsError={errors.insights}
              health={snapshot.health}
            />
          ) : (
            <DriftPanel
              drift={snapshot.drift}
              driftError={errors.drift}
              alerts={snapshot.alerts}
              report={snapshot.report}
              forecast={snapshot.forecast}
            />
          )}
        </section>

        <div className="main-info">
          <button
            type="button"
            className="main-info__button"
            aria-label="About model location coverage"
            aria-describedby="model-coverage-tip"
          >
            !
          </button>
          <div
            className="main-info__tooltip"
            id="model-coverage-tip"
            role="tooltip"
          >
            <strong>Trained for Lahore only</strong>
            <span>
              The ML models are trained on Lahore data and are most accurate
              there. You can still search any other location — its forecast is
              fetched live from Open-Meteo weather and air-quality APIs.
            </span>
          </div>
        </div>
      </main>
    </div>
  );
}
