# AgentWeather Dashboard

React + Vite + TypeScript dashboard for the AgentWeather API. It uses only real
endpoint data from the FastAPI backend and surfaces honest loading, empty,
stale, partial-error, and offline states. Unavailable backend fields (training
history, data-quality metrics, MAE/R², champion-specific SHAP/LIME) are shown
as not available rather than mocked.

## Local development

Start the backend on port `7860` from the repository root:

```bash
ATMOS_SKIP_BOOTSTRAP=true .venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 7860
```

Then start the dashboard:

```bash
cd dashboard
npm install
npm run dev
```

Vite proxies `/api` and `/assets` to `http://127.0.0.1:7860` by default.
Open http://localhost:5173.

To point at a remote backend locally, create `.env.local` in `dashboard/` and
set:

```bash
VITE_API_BASE_URL=https://your-space-host.hf.space
```

When `VITE_API_BASE_URL` is set, requests go directly to that origin (CORS
applies). When it is unset in a production build, the app defaults to
`https://cmd-hmn-atmos.hf.space`.

## Production build

```bash
npm run build
```

Output is written to `dashboard/dist`.

## Vercel

- Root Directory: `dashboard`
- Framework Preset: Vite
- Build Command: `npm run build`
- Output Directory: `dist`
- Environment variable: `VITE_API_BASE_URL` set to the deployed Hugging Face
  Space origin (for example `https://cmd-hmn-atmos.hf.space`) if different from
  the default above.
- Add the Vercel custom domain `weather.hafiz0muhmmadnoro.site` in Vercel, then
  add the DNS record Vercel shows in Cloudflare with proxy status **DNS only**.

## Backend CORS

The FastAPI defaults now allow:

- `https://hafiz-muhammad-noor.site`
- `https://weather.hafiz0muhmmadnoro.site`
- `http://localhost:3000`
- `http://localhost:5173`

If the Space sets `ALLOWED_ORIGINS`, include the dashboard origin in that
comma-separated value (or unset it to use the defaults) and restart/redeploy the
Space.
