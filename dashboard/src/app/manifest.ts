import type { MetadataRoute } from "next";

export default function manifest(): MetadataRoute.Manifest {
  return {
    name: "AgentWeather | Forecast & MLOps Intelligence",
    short_name: "AgentWeather",
    description:
      "Autonomous 24-hour weather and air quality forecasting dashboard powered by PyTorch ensembles and LangGraph MLOps agents.",
    start_url: "/",
    display: "standalone",
    background_color: "#eef2f7",
    theme_color: "#0f172a",
    icons: [
      {
        src: "/favicon.svg",
        sizes: "any",
        type: "image/svg+xml",
      },
    ],
  };
}
