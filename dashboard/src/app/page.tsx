import App from "../App";
import { fetchInitialDashboardData } from "../lib/server-api";

export const revalidate = 60;

export default async function HomePage() {
  const initial = await fetchInitialDashboardData();
  const latest = initial.snapshot.forecast?.latest?.predictions;
  const champion = initial.snapshot.health?.champion;

  return (
    <>
      <div className="sr-only">
        <h1>AgentWeather — Lahore 24-Hour AI Weather &amp; AQI Forecast</h1>
        <p>
          Autonomous multi-metric forecasting dashboard for Lahore, Pakistan
          with live Open-Meteo coverage worldwide, model benchmarks, drift
          monitoring, and LangGraph agent reports.
        </p>
        {latest && (
          <p>
            Latest Lahore forecast: AQI {Math.round(latest.y_aqi ?? 0)},
            Temperature {Math.round(latest.y_temp ?? 0)}°C, Humidity{" "}
            {Math.round(latest.y_humidity ?? 0)}%, Wind{" "}
            {Math.round((latest.y_wind_speed ?? 0) * 3.6)} km/h
            {champion ? `, active champion ${champion}` : ""}.
          </p>
        )}
      </div>

      <App
        initialSnapshot={initial.hasData ? initial.snapshot : undefined}
        initialHistoryHourly={
          initial.hasData ? initial.historyHourly : undefined
        }
        initialGithubReportMarkdown={
          initial.hasData ? initial.githubReportMarkdown : undefined
        }
      />
    </>
  );
}
