<div align="center">

# AgentWeather FastAPI Backend (HuggingFace Spaces)

Gradio + FastAPI service on HuggingFace Spaces powering the live Next.js dashboard ([weather.hafiz-muhammad-noor.site](https://weather.hafiz-muhammad-noor.site)) and `cron-job.org` / GitHub Actions watchdog triggers, with LangGraph drift-gated retraining, Hopsworks cache sync, and automatic GitHub report publishing.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.163+-009688?logo=fastapi&logoColor=white)
![HuggingFace](https://img.shields.io/badge/deploy-HF%20Spaces%20Gradio%20%2B%20FastAPI-FFD21E)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

Contents

- [Endpoints](#endpoints)
- [Environment Secrets & Variables](#environment-secrets--variables)
- [Local Run](#local-run)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## Endpoints

### Public Read Endpoints (`GET`)

| Endpoint | Purpose |
| --- | --- |
| `GET /api/health` | Service status, active champions by family (`baseline`, `statistical`, `deep`, `gbdt`, `hybrid`), and background job lock status |
| `GET /api/models` | Registered model families, champions, and leaderboards (`baseline`, `statistical`, `deep`, `gbdt`, `hybrid`) |
| `GET /api/forecast` | Live 24h hourly forecast curve (`t+1h..t+24h`) for all 6 metrics; supports `?family=auto|baseline|statistical|deep|gbdt|hybrid`, `?hours=24` (`1..168`), and `?limit=216` (defaults to active global champion `hybrid_k4_v1_hybrid`) |
| `GET /api/report` | Latest news-style weather report (`reports/README.md` + `reports.jsonl`) |
| `GET /api/github-report` | GitHub `reports/README.md` markdown fallback when local Space state is cold |
| `GET /api/report/chart` | 2×3 24-hour forecast PNG chart (`reports/latest_forecast.png`, with GitHub fallback) |
| `GET /api/alerts` | Active hazard alerts (`general_public`, `sensitive_groups`, `outdoor_workers`); supports `?hours=24` (`1..168`) |
| `GET /api/drift` | Data/model drift events and failed LLM call log; supports `?limit=50` (`1..500`) |
| `GET /api/insights` | SHAP/LIME JSON summaries and static EDA/model chart URLs (`/assets/...`) |

### Protected Cron-Ping Endpoints (`POST`, Header `X-API-Key: <CRON_SECRET>`)

| Endpoint | Behavior |
| --- | --- |
| `POST /api/trigger/hourly` | Returns `202 Accepted` immediately; runs live fetch (pushed to Hopsworks), causal gap-bridged preprocess (with automatic history backfill if a continuity gap is detected), and hourly LangGraph agents in background (0 GitHub commits; serves live via `/api/*`) |
| `POST /api/trigger/daily` | Returns `202 Accepted` immediately; runs full daily LangGraph pipeline (retrains only when model drift crosses threshold) and commits fresh `reports/README.md` + `reports/latest_forecast.png` to GitHub `main` (`[skip ci]`). |

## GitHub Report Sync & Status Monitoring

- **Automatic report publishing (`api/github_sync.py`):** When `GITHUB_TOKEN` is set in HF Space Secrets, daily briefings (`POST /api/trigger/daily` only — 0 GitHub commits on hourly runs) commit `reports/README.md` + `reports/latest_forecast.png` atomically to `cmd-HMN/atmos-forecast` (`main`) with `[skip ci]` so it does not re-trigger `deploy_hf.yml`.
- **Space Wake & Watchdog (`scripts/trigger_hf_space.sh`, `.github/workflows/hf_trigger.yml`):** Wakes sleeping HuggingFace Spaces and triggers `hourly`, `daily`, or `watchdog` (verifies a daily run succeeded and triggers one if missed).
- **Private Space Dashboard Access:** The Next.js dashboard (`dashboard/`) proxies `/api/*` and `/assets/*` server-side with `Authorization: Bearer <HF_TOKEN>`, allowing the Space to stay private.
- **How to check completion:**
  - `GET /api/health` reports nested `job` status (`job.running`, `job.current_job`, `job.last_job`, `job.last_status`, `job.last_run_utc`, `job.last_error`).
  - `GET /api/report` returns the latest briefing markdown and `latest.time_utc`.
  - GitHub `main` shows a fresh `docs(report): update daily weather report [skip ci]` commit immediately after the daily HF run completes.

## Environment Secrets & Variables

- **Secrets:** `HOPS`, `GROQ_API_KEY`, `CRON_SECRET`, `GITHUB_TOKEN` *(optional, fine-grained PAT with `Contents: Read and write` for auto-syncing `reports/`)*, `OMT` *(optional)*
- **Variables:** `GROQ_MODEL=openai/gpt-oss-20b`, `ALLOWED_ORIGINS=https://hafiz-muhammad-noor.site,http://localhost:3000`, `GITHUB_REPO=cmd-HMN/atmos-forecast`, `GITHUB_BRANCH=main`, `ATMOS_RETRAIN_DEEP=0` *(recommended on 2-vCPU HF Spaces to freeze PyTorch deep weights and retrain fast tabular/GBDT + hybrid SLSQP weights on drift)*

## Local Run

```bash
ATMOS_SKIP_BOOTSTRAP=true uv run uvicorn api.app:app --reload --port 7860
```

---

## Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [HuggingFace Docker Spaces](https://huggingface.co/docs/hub/spaces-sdks-docker)
- [Hopsworks Feature Store](https://www.hopsworks.ai/)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
