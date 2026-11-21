import pytest


@pytest.fixture
def fake_weather_payload():
    return {
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
            "temperature_2m": [20.0, 19.5],
            "relative_humidity_2m": [60.0, 62.0],
            "pressure_msl": [1013.0, 1012.8],
            "wind_speed_10m": [2.5, 3.0],
            "wind_direction_10m": [90.0, 95.0],
            "precipitation": [0.0, 0.2],
            "cloud_cover": [10, 20],
            "dew_point_2m": [11.0, 11.5],
            "apparent_temperature": [20.0, 19.3],
            "surface_pressure": [982.0, 981.8],
            "shortwave_radiation_instant": [0.0, 0.0],
            "direct_radiation": [0.0, 0.0],
            "diffuse_radiation": [0.0, 0.0],
            "wind_gusts_10m": [5.0, 6.0],
            "weather_code": [0, 1],
            "is_day": [0, 0],
        }
    }


@pytest.fixture
def fake_air_payload():
    return {
        "hourly": {
            "time": ["2024-01-01T00:00", "2024-01-01T01:00"],
            "us_aqi": [50, 52],
            "pm2_5": [15.0, 16.0],
            "pm10": [30.0, 32.0],
            "uv_index": [0.0, 0.0],
            "uv_index_clear_sky": [0.0, 0.0],
            "nitrogen_dioxide": [20.0, 22.0],
            "carbon_monoxide": [300.0, 310.0],
            "sulphur_dioxide": [6.0, 6.2],
            "ozone": [25.0, 24.0],
            "dust": [10.0, 11.0],
            "aerosol_optical_depth": [0.3, 0.32],
        }
    }


@pytest.fixture
def fake_live_weather_payload():
    return {
        "current": {
            "time": 1700000000,
            "temperature_2m": 22.5,
            "relative_humidity_2m": 55.0,
            "pressure_msl": 1012.3,
            "wind_speed_10m": 3.4,
            "wind_direction_10m": 180.0,
            "rain": 0.0,
            "uv_index": 5.0,
            "cloud_cover": 20,
            "dew_point_2m": 12.0,
            "apparent_temperature": 23.0,
            "surface_pressure": 980.0,
            "shortwave_radiation_instant": 450.0,
            "direct_radiation": 300.0,
            "diffuse_radiation": 150.0,
            "wind_gusts_10m": 6.5,
            "weather_code": 1,
            "is_day": 1,
        },
        "hourly": {
            "precipitation_probability": [15],
        },
    }


@pytest.fixture
def fake_live_air_payload():
    return {
        "current": {
            "time": 1700000000,
            "us_aqi": 42,
            "pm2_5": 12.3,
            "pm10": 25.1,
            "uv_index_clear_sky": 6.0,
            "nitrogen_dioxide": 18.2,
            "carbon_monoxide": 250.0,
            "sulphur_dioxide": 5.1,
            "ozone": 30.5,
            "dust": 8.0,
            "aerosol_optical_depth": 0.25,
        }
    }
