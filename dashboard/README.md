<div align="center">

# AgentWeather Dashboard

Next.js 16 App Router web application for the AgentWeather forecasting platform, with SSR, SEO, live worldwide Open-Meteo forecasts, model benchmarks, and LangGraph agent telemetry.

[![Live App](https://img.shields.io/badge/live%20app-weather.hafiz--muhammad--noor.site-111111?logo=vercel&logoColor=white)](https://weather.hafiz-muhammad-noor.site)
[![Next.js](https://img.shields.io/badge/Next.js-16.5-000000?logo=nextdotjs&logoColor=white)](https://nextjs.org/)
[![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5.9-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](../LICENSE)

</div>

---

> **Live App:** [https://weather.hafiz-muhammad-noor.site](https://weather.hafiz-muhammad-noor.site)

<video src="../assets/atmos-demo.mp4" controls muted playsinline width="100%"></video>

*[Watch Product Demo (`assets/atmos-demo.mp4`)](../assets/atmos-demo.mp4)*

The dashboard consumes real endpoint data from the FastAPI backend (`api/`) and surfaces honest loading, empty, stale, partial-error, and offline states without mocking unavailable fields.

Contents

- [Features](#features)
- [Backend Proxy (Private Hugging Face Space)](#backend-proxy-private-hugging-face-space)
- [Local Development](#local-development)
- [Production Build & Verification](#production-build--verification)
- [Vercel Deployment](#vercel-deployment)
- [Project Structure](#project-structure)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Features

- **SSR & SEO (`src/app/`):** Incremental Static Regeneration (`revalidate = 60`) preloads dashboard data server-side (`src/lib/server-api.ts`), paired with JSON-LD structured data, dynamic Open Graph image (`opengraph-image.tsx`), `sitemap.ts`, `robots.ts`, `manifest.ts`, and Vercel Analytics (`@vercel/analytics/next`).
- **Four Lazy-Loaded Views:**
  - **Overview & Forecast:** 12-to-12 forecast chart with observed actuals overlay, hourly forecast strip, 6 metric cards (`AQI`, `Temperature`, `Humidity`, `UV Index`, `Wind`, `Rain`), and live model family switcher (`auto`, `baseline`, `statistical`, `deep`, `gbdt`, `hybrid`).
  - **Models & Metrics:** Active champion summary, family leaderboards (`val` and `test` RMSE gains), KPI counts, and per-target RMSE comparisons.
  - **EDA & Explainability:** SHAP/LIME feature attributions and 19 diagnostic EDA/model charts proxied from `/api/insights` and `/assets/*`.
  - **Agents:** Deterministic hazard alerts, latest LangGraph weather briefing (with GitHub report fallback), drift events, and agent audit timeline.
- **Worldwide Location Picker (`LocationPicker.tsx`):** Defaults to Lahore's ML-powered 24-hour forecast and supports live Open-Meteo geocoding and weather/AQI forecasts for any location worldwide.
- **Metric-Aware Units & Adaptive Visuals:** Per-metric unit selectors (AQI `US`/`EU`, Temperature `°C`/`°F`, Wind `km/h`/`mph`, Rain `mm`/`in`), time-of-day skyline lighting (`Skyline.tsx`), and per-tab skeleton loaders (`DashboardSkeleton.tsx`).

## Backend Proxy (Private Hugging Face Space)

The Hugging Face Space can stay private. The browser never receives `HF_TOKEN`:

- **Server-side SSR hydration:** `src/lib/server-api.ts` fetches upstream JSON from `HF_SPACE_URL` with `Authorization: Bearer <HF_TOKEN>` during server renders.
- **Same-origin API & asset proxy:** `src/app/api/[...path]/route.ts` proxies `GET` and `HEAD` requests for `/api/*` and `/assets/*` (rewritten via `next.config.ts`), injects `Authorization: Bearer <HF_TOKEN>` server-side, and applies `Cache-Control` headers (`s-maxage` + `stale-while-revalidate`).

Create `.env.local` inside `dashboard/` (gitignored):

```env
HF_SPACE_URL=https://cmd-hmn-atmos.hf.space
HF_TOKEN=hf_your_read_token
NEXT_PUBLIC_SITE_URL=http://localhost:3000
```

> Use a Hugging Face **read** token. Never prefix `HF_TOKEN` with `NEXT_PUBLIC_` — any `NEXT_PUBLIC_*` variable is embedded into the public client bundle.

## Local Development

```bash
cd dashboard
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000).

To point the dashboard at a local FastAPI backend instead of the Hugging Face Space, set in `dashboard/.env.local`:

```env
HF_SPACE_URL=http://127.0.0.1:7860
HF_TOKEN=
```

Start the FastAPI backend from the repository root:

```bash
ATMOS_SKIP_BOOTSTRAP=true uv run uvicorn api.app:app --host 127.0.0.1 --port 7860
```

## Production Build & Verification

```bash
cd dashboard
npm run typecheck
npm run build
npm run start
```

The production build writes Next.js output to `dashboard/.next`.

## Vercel Deployment

`dashboard/vercel.json` pins `"framework": "nextjs"` and `"outputDirectory": ".next"`.

- **Root Directory:** `dashboard`
- **Framework Preset:** `Next.js`
- **Build Command:** `npm run build`
- **Output Directory:** `.next`
- **Environment Variables:**
  - `HF_TOKEN` — required, Hugging Face read token for the private Space (server-side only)
  - `HF_SPACE_URL` — optional, defaults to `https://cmd-hmn-atmos.hf.space`
  - `NEXT_PUBLIC_SITE_URL` — optional, defaults to `https://weather.hafiz-muhammad-noor.site` (or Vercel production URL)
- **Custom Domain:** `weather.hafiz-muhammad-noor.site` (configure DNS record in Cloudflare with proxy status **DNS only**).

## Project Structure

- `src/app/` — Next.js App Router pages, layout, SEO routes (`robots.ts`, `sitemap.ts`, `manifest.ts`, `opengraph-image.tsx`), and proxy Route Handler (`api/[...path]/route.ts`).
- `src/components/` — UI panels (`OverviewPanel`, `ModelsPanel`, `InsightsPanel`, `DriftPanel`), `Sidebar`, `ForecastChart`, `HourlyForecastStrip`, `LocationPicker`, `MetricCard`, `AlertWarning`, `Skyline`, and `DashboardSkeleton`.
- `src/lib/` — server-side API fetcher (`server-api.ts`), Open-Meteo location search/live weather (`location.ts`), metric/unit conversions (`metrics.ts`), and timestamp/number formatters (`format.ts`).
- `src/api.ts` & `src/types.ts` — client fetch helpers and shared TypeScript payload contracts.

---

## Resources

- [Next.js App Router Documentation](https://nextjs.org/docs/app)
- [Vercel Analytics](https://vercel.com/docs/analytics)
- [Open-Meteo Weather & Geocoding APIs](https://open-meteo.com/en/docs)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
