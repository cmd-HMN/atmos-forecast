# Data Module

Automated weather and air quality data collection pipeline using the Open-Meteo API.

## How to Run

Run all commands using `uv`:

### 1. Historical Data Backfill

Fetches historical archive data based on the configured dates or years and saves to `dataset/raw/`:

```bash
# Uses YEARS from .env by default
uv run python -m data history

# Custom date range
uv run python -m data history --start 2022-08-01 --end 2026-11-17

# Custom year range and location
uv run python -m data history --years 2 --lat 31.558 --lon 74.35071
```

### 2. Live Data Ingestion

Fetches current weather and air quality conditions and appends them to `dataset/live/`:

```bash
uv run python -m data live

# Custom location override
uv run python -m data live --lat 31.558 --lon 74.35071 --tz Asia/Karachi
```

### 3. Run Both

Running without subcommands executes history backfill followed by live fetch:

```bash
uv run python -m data
```

## Python API Usage

The pipeline can also be called directly in Python or Jupyter notebooks:

```python
from data.fetchers.history import fetch_history, run_history
from data.fetchers.live import fetch_live, run_live

# Run configured orchestrators
run_history()
run_live()

# Or call functional fetchers with explicit arguments
df_hist = fetch_history(31.558, 74.35071, "Asia/Karachi", "2023-01-01", "2023-12-31")
df_live = fetch_live(31.558, 74.35071, "Asia/Karachi")
```
