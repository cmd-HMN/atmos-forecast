import { Activity, CloudRain, Droplets, Sun, Thermometer, Wind } from "lucide-react";

import type { MetricId } from "../lib/metrics";

export function MetricIcon({
  metric,
  size = 18,
}: {
  metric: MetricId;
  size?: number;
}) {
  switch (metric) {
    case "aqi":
      return <Activity size={size} strokeWidth={1.9} aria-hidden="true" />;
    case "temp":
      return <Thermometer size={size} strokeWidth={1.9} aria-hidden="true" />;
    case "humidity":
      return <Droplets size={size} strokeWidth={1.9} aria-hidden="true" />;
    case "uv":
      return <Sun size={size} strokeWidth={1.9} aria-hidden="true" />;
    case "wind":
      return <Wind size={size} strokeWidth={1.9} aria-hidden="true" />;
    case "rain":
      return <CloudRain size={size} strokeWidth={1.9} aria-hidden="true" />;
  }
}
