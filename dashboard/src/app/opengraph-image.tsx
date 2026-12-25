import { ImageResponse } from "next/og";

export const alt = "AgentWeather — Lahore AI Weather & AQI Forecast Dashboard";
export const size = { width: 1200, height: 630 };
export const contentType = "image/png";

export default function OpenGraphImage() {
  return new ImageResponse(
    (
      <div
        style={{
          width: "100%",
          height: "100%",
          display: "flex",
          flexDirection: "column",
          justifyContent: "space-between",
          padding: "64px 72px",
          background: "linear-gradient(135deg, #0f172a 0%, #1e293b 100%)",
          color: "#f8fafc",
          fontFamily: "system-ui, sans-serif",
        }}
      >
        <div
          style={{
            display: "flex",
            alignItems: "center",
            gap: "14px",
            fontSize: 22,
            fontWeight: 600,
            letterSpacing: "0.06em",
            textTransform: "uppercase",
            color: "#94a3b8",
          }}
        >
          <span
            style={{
              width: 12,
              height: 12,
              borderRadius: "999px",
              background: "#22c55e",
            }}
          />
          AgentWeather · Atmos MLOps
        </div>

        <div style={{ display: "flex", flexDirection: "column", gap: "18px" }}>
          <div
            style={{
              fontSize: 64,
              fontWeight: 800,
              lineHeight: 1.08,
              letterSpacing: "-0.03em",
            }}
          >
            Lahore AI Weather &amp; AQI Forecast
          </div>
          <div
            style={{
              fontSize: 28,
              lineHeight: 1.4,
              color: "#cbd5e1",
              maxWidth: "920px",
            }}
          >
            24-hour multi-metric forecasting powered by PyTorch deep learning
            ensembles, statistical models, and autonomous LangGraph agents.
          </div>
        </div>

        <div
          style={{
            display: "flex",
            gap: "16px",
            fontSize: 20,
            color: "#e2e8f0",
          }}
        >
          {["AQI", "Temperature", "Humidity", "UV Index", "Wind", "Rain"].map(
            (metric) => (
              <div
                key={metric}
                style={{
                  padding: "10px 20px",
                  borderRadius: "999px",
                  border: "1px solid rgba(255,255,255,0.18)",
                  background: "rgba(255,255,255,0.06)",
                }}
              >
                {metric}
              </div>
            ),
          )}
        </div>
      </div>
    ),
    { ...size },
  );
}
