<div align="center">

# AgentWeather FastAPI Backend (HuggingFace Spaces)

Containerized FastAPI service powering the external React/Next.js dashboard and `cron-job.org` ping triggers, with LangGraph drift-gated retraining and Hopsworks cache fallback.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.163+-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/deploy-HF%20Spaces%20Docker-FFD21E)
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
| `GET /api/health` | Service status, active champion, and background job lock status |
| `GET /api/forecast` | Live 24h hourly forecast curve (`t+1h..t+24h`) for all 6 metrics |
| `GET /api/report` | Latest news-style weather report (`reports/README.md` + `reports.jsonl`) |
| `GET /api/report/chart` | 2×3 24-hour forecast PNG chart (`reports/latest_forecast.png`) |
| `GET /api/alerts` | Active hazard alerts (`general_public`, `sensitive_groups`, `outdoor_workers`) |
| `GET /api/drift` | Data/model drift events and failed LLM call log |
| `GET /api/insights` | SHAP/LIME JSON summaries and static EDA/model chart URLs (`/assets/...`) |

### Protected Cron-Ping Endpoints (`POST`, Header `X-API-Key: <CRON_SECRET>`)

| Endpoint | Behavior |
| --- | --- |
| `POST /api/trigger/hourly` | Returns `202 Accepted` immediately; runs live fetch, preprocess, and hourly LangGraph agents in background |
| `POST /api/trigger/daily` | Returns `202 Accepted` immediately; runs daily report + LangGraph Drift Agent (retrains only when model drift crosses threshold) |

## Environment Secrets & Variables

- **Secrets:** `HOPS`, `GROQ_API_KEY`, `CRON_SECRET`, `OMT` *(optional)*
- **Variables:** `GROQ_MODEL=openai/gpt-oss-20b`, `ALLOWED_ORIGINS=https://hafiz-muhammad-noor.site,http://localhost:3000`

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
