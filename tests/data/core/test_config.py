import pytest

from data.core.config import PROJECT_ROOT, load_config, resolve_history_dates
from data.core.exceptions import DataValidationError


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (None, "74.35"),
        ("31.55", None),
        (None, None),
    ],
    ids=["missing_lat", "missing_lon", "missing_both"],
)
def test_load_config__missing_lat_or_lon__raises_data_validation_error(
    monkeypatch, tmp_path, lat, lon
):
    monkeypatch.setattr("data.core.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.delenv("LAT", raising=False)
    monkeypatch.delenv("LON", raising=False)
    if lat is not None:
        monkeypatch.setenv("LAT", lat)
    if lon is not None:
        monkeypatch.setenv("LON", lon)
    with pytest.raises(DataValidationError, match="Missing LAT or LON"):
        load_config(tmp_path / "missing.yaml")


def test_load_config__reads_from_config_yaml(monkeypatch, tmp_path):
    monkeypatch.setattr("data.core.config.load_dotenv", lambda *a, **k: None)
    for key in ("LAT", "LON", "TZ", "CITY", "YEARS"):
        monkeypatch.delenv(key, raising=False)
    cfg_file = tmp_path / "config.yaml"
    cfg_file.write_text(
        "location:\n  name: Lahore\n  lat: 31.558\n  lon: 74.35071\n  tz: Asia/Karachi\n"
        "history:\n  years: 4\n",
        encoding="utf-8",
    )
    cfg = load_config(cfg_file)
    assert cfg["location"]["name"] == "Lahore"
    assert cfg["location"]["tz"] == "Asia/Karachi"
    assert cfg["history"]["years"] == 4


def test_load_config__sample_config_yaml__valid(monkeypatch):
    monkeypatch.setattr("data.core.config.load_dotenv", lambda *a, **k: None)
    for key in ("LAT", "LON", "TZ", "CITY", "YEARS"):
        monkeypatch.delenv(key, raising=False)
    cfg = load_config(PROJECT_ROOT / "sample.config.yaml")
    assert -90.0 <= cfg["location"]["lat"] <= 90.0
    assert -180.0 <= cfg["location"]["lon"] <= 180.0
    assert cfg["location"]["tz"]


def test_load_config__missing_tz__raises_data_validation_error(monkeypatch):
    monkeypatch.setenv("LAT", "31.55")
    monkeypatch.setenv("LON", "74.35")
    monkeypatch.setenv("TZ", "")
    with pytest.raises(DataValidationError, match="Missing TZ environment variable"):
        load_config()


@pytest.mark.parametrize(
    "lat",
    [-90.01, 90.01, -150.0, 100.0],
    ids=["below_min", "above_max", "far_below", "far_above"],
)
def test_load_config__latitude_out_of_bounds__raises_data_validation_error(
    monkeypatch, lat
):
    monkeypatch.setenv("LAT", str(lat))
    monkeypatch.setenv("LON", "74.35")
    monkeypatch.setenv("TZ", "UTC")
    with pytest.raises(DataValidationError, match="Coordinates out of bounds"):
        load_config()


@pytest.mark.parametrize(
    "lon",
    [-180.01, 180.01, -200.0, 200.0],
    ids=["below_min", "above_max", "far_below", "far_above"],
)
def test_load_config__longitude_out_of_bounds__raises_data_validation_error(
    monkeypatch, lon
):
    monkeypatch.setenv("LAT", "31.55")
    monkeypatch.setenv("LON", str(lon))
    monkeypatch.setenv("TZ", "UTC")
    with pytest.raises(DataValidationError, match="Coordinates out of bounds"):
        load_config()


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        ("-90.0", "-180.0"),
        ("90.0", "180.0"),
        ("0.0", "0.0"),
    ],
    ids=["south_west", "north_east", "equator_meridian"],
)
def test_load_config__boundary_coordinates__accepted(monkeypatch, lat, lon):
    monkeypatch.setenv("LAT", lat)
    monkeypatch.setenv("LON", lon)
    monkeypatch.setenv("TZ", "UTC")
    cfg = load_config()
    assert cfg["location"]["lat"] == float(lat)
    assert cfg["location"]["lon"] == float(lon)


def test_resolve_history_dates__years_based_range__calculates_start_from_end(
    pinned_now,
):
    start, end = resolve_history_dates(
        start=None,
        end="2025-06-10",
        years=2,
        default_start="2022-01-01",
        lag_days=5,
    )
    assert start == "2023-06-10"
    assert end == "2025-06-10"


def test_resolve_history_dates__end_lag_buffer__subtracts_lag_days_from_now(
    pinned_now,
):
    start, end = resolve_history_dates(
        start=None,
        end=None,
        years=None,
        default_start="2022-08-01",
        lag_days=5,
    )
    assert start == "2022-08-01"
    assert end == "2025-06-10"


def test_resolve_history_dates__leap_year__calculates_correct_offset():
    start, end = resolve_history_dates(
        start="2024-02-29",
        end="2026-01-01",
        years=1,
        default_start="2022-01-01",
        lag_days=5,
    )
    assert start == "2024-02-29"
    assert end == "2025-02-28"


def test_resolve_history_dates__start_after_end__raises_validation_error():
    with pytest.raises(DataValidationError, match="Start date is after end date"):
        resolve_history_dates(
            start="2025-01-01",
            end="2024-01-01",
            years=None,
            default_start="2022-01-01",
            lag_days=5,
        )
