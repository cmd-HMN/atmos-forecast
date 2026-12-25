# AgentWeather Dashboard

React + Vite + TypeScript dashboard for the AgentWeather API. It uses only real
endpoint data from the FastAPI backend and surfaces honest loading, empty,
stale, partial-error, and offline states. Unavailable backend fields (training
history, data-quality metrics, MAE/R², champion-specific SHAP/LIME) are shown
as not available rather than mocked.

## Backend proxy (private Hugging Face Space)

The Space can stay private. The dashboard never receives the Hugging Face token:

- **Local dev:** Vite's dev-server proxy adds `Authorization: Bearer <HF_TOKEN>`
  to `/api/*` and `/assets/*` requests.
- **Vercel:** the Edge Function in `api/[...path].ts` proxies GET/HEAD requests
  for those paths and adds the token server-side.

Create `.env.local` in `dashboard/` (gitignored):

```env
HF_SPACE_URL=https://cmd-hmn-atmos.hf.space
HF_TOKEN=hf_your_read_token
```

Use a Hugging Face **read** token. Do **not** prefix it with `VITE_` — every
`VITE_*` variable is embedded in the public browser bundle.

## Local development

```bash
cd dashboard
npm install
npm run dev
```

Open http://localhost:5173.

To use a local FastAPI backend instead of the Hugging Face Space, set in
`.env.local`:

```env
HF_SPACE_URL=http://127.0.0.1:7860
HF_TOKEN=
```

Start the backend from the repository root:

```bash
ATMOS_SKIP_BOOTSTRAP=true .venv/bin/python -m uvicorn api.app:app --host 127.0.0.1 --port 7860
```

## Production build

```bash
npm run build
```

Output is written to `dashboard/dist`. `VITE_API_BASE_URL` is only needed when
bypassing the same-origin proxy; leave it unset for normal Vercel/private-Space
use.

## Vercel

- Root Directory: `dashboard`
- Framework Preset: Vite
- Build Command: `npm run build`
- Output Directory: `dist`
- Environment variables:
  - `HF_TOKEN` — required, read token for the private Space (server-side only)
  - `HF_SPACE_URL` — optional, defaults to `https://cmd-hmn-atmos.hf.space`
- Remove any old `VITE_API_BASE_URL` variable pointing at the Space; it would
  bypass the token proxy.
- Add the Vercel custom domain `weather.hafiz0muhmmadnoro.site` in Vercel, then
  add the DNS record Vercel shows in Cloudflare with proxy status **DNS only**.

Because requests reach the Space from Vercel/Vite server-side, browser CORS
does not apply. The FastAPI defaults still allow the dashboard origins if you
choose to make the Space public later or call it directly:

- `https://hafiz-muhammad-noor.site`
- `https://weather.hafiz0muhmmadnoro.site`
- `http://localhost:3000`
- `http://localhost:5173`
