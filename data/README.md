<div align="center">

# AgentWeather Data Layer

Hourly weather and air quality datasets for Lahore, built from Open-Meteo.

![Python](https://img.shields.io/badge/python-3.12+-3776AB?logo=python&logoColor=white)
![Data Source](https://img.shields.io/badge/data-Open--Meteo-1e88e5)
![Tests](https://img.shields.io/badge/tests-56%20passed-0A9EDC?logo=pytest&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

The AgentWeather data layer is a Python package that provides two datasets:

- A **history** dataset: years of hourly weather and air quality observations for training forecasting models.
- A **live** dataset: an ongoing log of current observations, one row per execution, for inference and evaluation against observed outcomes.

It serves as the data ingestion stage of AgentWeather (atmos), a multi-metric weather and air quality forecasting system. Downstream model training, forecasting agents, and the dashboard consume the CSV files produced by this package.

Contents

- [More About the Data Layer](#more-about-the-data-layer)
    - [Two Datasets, One Schema](#two-datasets-one-schema)
    - [Components](#components)
    - [Architecture](#architecture)
- [Installation](#installation)
    - [From Source](#from-source)
    - [Configuration](#configuration)
- [Getting Started](#getting-started)
    - [Historical Data](#historical-data)
    - [Live Data](#live-data)
- [Dataset Reference](#dataset-reference)
    - [Columns](#columns)
    - [History vs Live](#history-vs-live)
    - [Column Groups for Modelling](#column-groups-for-modelling)
- [Design Notes](#design-notes)
    - [Known Limitations](#known-limitations)
- [Testing](#testing)
- [Resources](#resources)
- [Data Source and License](#data-source-and-license)
- [Author](#author)

---

## More About the Data Layer

### Two Datasets, One Schema

| Dataset | Command        | Used for                       | Location        |
| ------- | -------------- | ------------------------------ | --------------- |
| History | `data history` | Training models                | `dataset/raw/`  |
| Live    | `data live`    | Inference and forecast scoring | `dataset/live/` |

Both datasets capture meteorological metrics (temperature, humidity, pressure, surface pressure, wind speed, wind direction, wind gusts, rain, radiation, cloud cover, dew point, apparent temperature, weather code, daylight indicator) and air quality metrics (US AQI, PM2.5, PM10, clear sky UV index, nitrogen dioxide, carbon monoxide, sulphur dioxide, ozone, dust, aerosol optical depth).

Both output CSV files contain 32 columns. They share 31 columns (27 feature columns and 4 metadata columns: `time`, `location`, `lat`, `lon`) and differ in two documented fields: `rain_prob` (live only) and `raining` (history only), detailed in [History vs Live](#history-vs-live).

Every feature is defined in `data/scheme/schema.py`: its output column name, API endpoint assignment, and parameter names for historical archive and live forecast endpoints. Query strings, rename maps, and column validations are generated from this schema.

### Components

The package consists of the following modules:

| Component       | Description                                                                                                              |
| --------------- | ------------------------------------------------------------------------------------------------------------------------ |
| `data.scheme`   | Central feature schema and helper functions generating query field lists, rename dictionaries, and expected column sets  |
| `data.core`     | Environment configuration loading, boundary validation, HTTP session with retry policies, logging, and custom exceptions |
| `data.fetchers` | Historical archive fetcher (`history`) and live conditions fetcher (`live`)                                              |
| `data.storage`  | Location slug formatting, file path generation, CSV export, and live row deduplication                                   |
| `data.cli`      | Argument parser and dispatch logic for CLI commands                                                                      |

### Architecture

![Data flow diagram](../assets/data-flow.png)

## Installation

### From Source

Prerequisites: Python 3.12 or later, git, and [uv](https://github.com/astral-sh/uv) (recommended) or pip.

```bash
git clone https://github.com/cmd-HMN/atmos-forecast.git
cd atmos-forecast

# Install dependencies using uv
uv sync
```

Or using pip:

```bash
git clone https://github.com/cmd-HMN/atmos-forecast.git
cd atmos-forecast
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

### Configuration

Create a `.env` file in the repository root:

```env
CITY=Lahore
LAT=31.558
LON=74.35071
TZ=Asia/Karachi
YEARS=4
```

| Variable                        | Required | Default                                     | Description                                                                     |
| ------------------------------- | -------- | ------------------------------------------- | ------------------------------------------------------------------------------- |
| `LAT`                           | yes      | none                                        | Latitude coordinate, between -90.0 and 90.0                                     |
| `LON`                           | yes      | none                                        | Longitude coordinate, between -180.0 and 180.0                                  |
| `TZ`                            | no       | `UTC`                                       | IANA timezone identifier for observation timestamps (cannot be empty)           |
| `CITY`                          | no       | `unknown`                                   | City name used for file naming and record metadata                              |
| `YEARS`                         | no       | none                                        | Default number of historical years to fetch when `--years` is omitted           |
| `START_DATE`                    | no       | `2022-08-01`                                | Default start date fallback if neither start date nor years is specified        |
| `END_LAG_DAYS`                  | no       | `5`                                         | Buffer days subtracted from the current date when computing historical end date |
| `OPEN_METEO_API_KEY` (or `OMT`) | no       | empty                                       | Open-Meteo commercial API key                                                   |
| `BASE_OM`                       | no       | `https://api.open-meteo.com/v1`             | Open-Meteo forecast endpoint base URL                                           |
| `AQ_BASE`                       | no       | `https://air-quality-api.open-meteo.com/v1` | Open-Meteo air quality endpoint base URL                                        |
| `ARCH_BASE`                     | no       | `https://archive-api.open-meteo.com/v1`     | Open-Meteo archive endpoint base URL                                            |
| `DATASET_DIR`                   | no       | `dataset`                                   | Directory path where output CSV files are stored                                |

Invalid coordinates or missing required variables raise `DataValidationError` before requests are sent.

## Getting Started

### Historical Data

```bash
uv run atmos data history --years 2
uv run atmos data history --start 2024-01-01 --end 2025-12-31
uv run atmos data history --lat 31.558 --lon 74.35071 --tz Asia/Karachi --years 1
```

_(You can also use `python -m data history` if running in an activated virtual environment)._

| Flag      | Type   | Description                                   |
| --------- | ------ | --------------------------------------------- |
| `--lat`   | float  | Latitude coordinate override                  |
| `--lon`   | float  | Longitude coordinate override                 |
| `--tz`    | string | IANA timezone override                        |
| `--start` | string | Start date (`YYYY-MM-DD`)                     |
| `--end`   | string | End date (`YYYY-MM-DD`)                       |
| `--years` | int    | Number of years back from calculated end date |

<<<<<<< Updated upstream
```python
from data.fetchers.history import fetch_history, history
from data.fetchers.live import fetch_live, live

# Run configured orchestrators
<<<<<<< HEAD
history()
live()
=======
run_history()
run_live()
=======
Output destination: `dataset/raw/<city>_hourly_<start>_<end>.csv`
>>>>>>> origin/main

### Live Data
>>>>>>> Stashed changes

```bash
uv run atmos data live
```

Fetches current meteorological and air quality observations, constructs a single observation record, and appends it to `dataset/live/<city>_live.csv`. If a record with an existing timestamp is fetched, the earlier row is replaced.

Running `data` with no subcommand executes both `history` and `live` using the values defined in `.env`.

Daily automated ingestion of historical observations is handled by the GitHub Actions workflow in `.github/workflows/prev_day.yml` (runs daily at `00:00 UTC` via `./scripts/prev_day.sh`).

## Dataset Reference

Both datasets contain 32 columns.

### Columns

| Column             | Description                              | Unit            | History Field                 | Live Field                    |
| ------------------ | ---------------------------------------- | --------------- | ----------------------------- | ----------------------------- |
| `time`             | Observation timestamp                    | ISO 8601 string | `time`                        | `time`                        |
| `location`         | Location name from reverse geocoding     | string          | n/a                           | n/a                           |
| `lat`              | Latitude coordinate                      | degrees         | n/a                           | n/a                           |
| `lon`              | Longitude coordinate                     | degrees         | n/a                           | n/a                           |
| `temp`             | Air temperature at 2 m                   | °C              | `temperature_2m`              | `temperature_2m`              |
| `humidity`         | Relative humidity at 2 m                 | %               | `relative_humidity_2m`        | `relative_humidity_2m`        |
| `pressure`         | Atmospheric pressure at sea level        | hPa             | `pressure_msl`                | `pressure_msl`                |
| `surface_pressure` | Surface pressure at ground elevation     | hPa             | `surface_pressure`            | `surface_pressure`            |
| `wind_speed`       | Wind speed at 10 m                       | m/s             | `wind_speed_10m`              | `wind_speed_10m`              |
| `wind_deg`         | Wind direction at 10 m                   | degrees         | `wind_direction_10m`          | `wind_direction_10m`          |
| `wind_gust`        | Wind gusts at 10 m                       | m/s             | `wind_gusts_10m`              | `wind_gusts_10m`              |
| `rain_mm`          | Rain precipitation amount                | mm              | `precipitation`               | `rain`                        |
| `rain_prob`        | Rain probability (live only)             | %               | not available                 | `precipitation_probability`   |
| `raining`          | Rain occurrence indicator (history only) | 0 or 1          | derived (`rain_mm >= 0.1`)    | not available                 |
| `cloud_cover`      | Total cloud cover percentage             | %               | `cloud_cover`                 | `cloud_cover`                 |
| `dew_point`        | Dew point temperature at 2 m             | °C              | `dew_point_2m`                | `dew_point_2m`                |
| `feels_like`       | Apparent temperature                     | °C              | `apparent_temperature`        | `apparent_temperature`        |
| `shortwave_rad`    | Instantaneous shortwave solar radiation  | W/m²            | `shortwave_radiation_instant` | `shortwave_radiation_instant` |
| `direct_rad`       | Direct solar radiation                   | W/m²            | `direct_radiation`            | `direct_radiation`            |
| `diffuse_rad`      | Diffuse solar radiation                  | W/m²            | `diffuse_radiation`           | `diffuse_radiation`           |
| `weather_code`     | WMO weather condition code               | integer         | `weather_code`                | `weather_code`                |
| `is_day`           | Day or night indicator                   | 0 or 1          | `is_day`                      | `is_day`                      |
| `uv_index`         | Ultraviolet radiation index              | index           | `uv_index` (air quality API)  | `uv_index` (weather API)      |
| `uv_clear_sky`     | Ultraviolet index under clear sky        | index           | `uv_index_clear_sky`          | `uv_index_clear_sky`          |
| `aqi`              | United States Air Quality Index          | index           | `us_aqi`                      | `us_aqi`                      |
| `pm25`             | Particulate matter $\le$ 2.5 µm          | µg/m³           | `pm2_5`                       | `pm2_5`                       |
| `pm10`             | Particulate matter $\le$ 10 µm           | µg/m³           | `pm10`                        | `pm10`                        |
| `no2`              | Nitrogen dioxide concentration           | µg/m³           | `nitrogen_dioxide`            | `nitrogen_dioxide`            |
| `co`               | Carbon monoxide concentration            | µg/m³           | `carbon_monoxide`             | `carbon_monoxide`             |
| `so2`              | Sulphur dioxide concentration            | µg/m³           | `sulphur_dioxide`             | `sulphur_dioxide`             |
| `o3`               | Ground-level ozone concentration         | µg/m³           | `ozone`                       | `ozone`                       |
| `dust`             | Atmospheric dust concentration           | µg/m³           | `dust`                        | `dust`                        |
| `aod`              | Aerosol optical depth                    | dimensionless   | `aerosol_optical_depth`       | `aerosol_optical_depth`       |

### History vs Live

- `rain_prob`: Available only in live data (`precipitation_probability` is generated by forecast models and is unavailable in reanalysis archives).
- `raining`: Calculated only in historical data as a binary classification target (`1` when `rain_mm >= 0.1`, otherwise `0`).

### Dataset Characteristics

- Historical dataset file: `dataset/raw/lahore_hourly_2022-09_2026-09.csv`
- Records: 35,088 hourly rows
- Coverage: `2022-09-01T00:00` to `2026-09-01T23:00` (4 years)
- File size: 5.5 MB
- Missing value share: 0.00% across all columns

### Column Groups for Modelling

Every column appears in exactly one group:

| Group                | Columns                                                                                                                                                       |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Metadata             | `time`, `location`, `lat`, `lon`                                                                                                                              |
| Forecasting Targets  | `temp`, `humidity`, `rain_mm`, `raining`, `uv_index`, `wind_speed`, `wind_deg`, `aqi`                                                                         |
| Weather Features     | `pressure`, `surface_pressure`, `cloud_cover`, `dew_point`, `feels_like`, `wind_gust`, `shortwave_rad`, `direct_rad`, `diffuse_rad`, `weather_code`, `is_day` |
| Air Quality Features | `pm25`, `pm10`, `no2`, `co`, `so2`, `o3`, `dust`, `aod`, `uv_clear_sky`                                                                                       |
| Live Only            | `rain_prob`                                                                                                                                                   |

## Design Notes

- **Central Schema**: A single schema in `data/scheme/schema.py` defines all features, API endpoints, parameter mappings, and output column names.
- **Explicit Endpoint Mapping**: Historical precipitation uses `precipitation` while live uses `rain`. `uv_index` is queried from the air quality API in history and from the weather API in live.
- **Visibility Removed**: Surface horizontal visibility is omitted because Open-Meteo's historical reanalysis dataset (ERA5) returns null for all historical records.
- **Isolated Derived Columns**: Derived features such as `raining` are calculated in separate transformation steps outside the raw API schema.
- **Live Fallback to Hourly**: If a requested parameter is missing from the `current` response block, the live fetcher extracts the first entry from the `hourly` block.
- **Explicit Error Handling**: Payload length mismatches, missing required columns, and out-of-bound coordinates raise `DataValidationError`. Network failures raise `DataFetchError`.
- **Deduplication on Ingestion**: Live observations are appended to `dataset/live/<city>_live.csv` with deduplication on the `time` index, retaining the latest record.

### Known Limitations

- **Instantaneous vs Hourly Aggregations**: Live `current` values are instantaneous point-in-time readings, whereas historical records represent hourly averages or totals.
- **Model Divergence**: Historical values are sourced from ERA5/CAMS reanalysis models, while live observations originate from operational forecast models (GFS/ICON).
- **Archive Publication Lag**: Historical data is subject to a 5-day publishing delay in ERA5 reanalysis (`END_LAG_DAYS=5`).
- **`rain_prob` Unavailability in History**: Rain probability is exclusively available in live forecast responses and cannot be backfilled into historical training sets.
- **Default Location**: Default coordinates in `.env` target Lahore (`LAT=31.558`, `LON=74.35071`). Other locations can be queried using CLI arguments (`--lat`, `--lon`, `--tz`).

## Testing

```bash
# Run test suite
uv run pytest

# Run tests with statement coverage
uv run --with pytest-cov pytest --cov=data --cov-report=term-missing
```

Or using pip:

```bash
pip install pytest pytest-cov
pytest --cov=data --cov-report=term-missing
```

The test suite contains 56 unit and behavioral tests under `tests/data/` with 79% statement coverage across the `data` package:

- `tests/data/scheme/`: Schema mapping uniqueness, live vs history column parity, exclusion of visibility.
- `tests/data/core/`: Coordinate bounds, missing environment variables, date range resolution, HTTP retries, exception handling, and API key sanitization.
- `tests/data/storage/`: Slug formatting, directory creation, CSV writing, and live record deduplication.
- `tests/data/fetchers/`: Expected column presence, `raining` threshold logic (0.1 mm), payload validation, and hourly fallback extraction.
- `tests/data/cli/`: CLI argument parsing, type casting, flag validation, and command dispatching.

All tests run without live network calls using mocked HTTP boundaries.

## Resources

- [Open-Meteo Historical Weather API Documentation](https://open-meteo.com/en/docs/historical-weather-api)
- [Open-Meteo Weather Forecast API Documentation](https://open-meteo.com/en/docs)
- [Open-Meteo Air Quality API Documentation](https://open-meteo.com/en/docs/air-quality-api)
- [US EPA Air Quality Index (AQI) Technical Assistance](https://www.airnow.gov/aqi/aqi-basics/)

## Data Source and License

Data is sourced from [Open-Meteo](https://open-meteo.com/), licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). Code in this repository is licensed under the [MIT License](../LICENSE).

## Author

Hafiz Muhammad Noor · [GitHub](https://github.com/cmd-HMN) · [Website](https://hafiz-muhammad-noor.site)
