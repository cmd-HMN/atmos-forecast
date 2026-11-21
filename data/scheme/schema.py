from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    column: str
    api: str
    hist_field: str | None
    live_field: str | None
    unit: str
    live_api: str | None = None


FEATURES: list[Feature] = [
    Feature("temp", "weather", "temperature_2m", "temperature_2m", "°C"),
    Feature(
        "humidity",
        "weather",
        "relative_humidity_2m",
        "relative_humidity_2m",
        "%",
    ),
    Feature("pressure", "weather", "pressure_msl", "pressure_msl", "hPa"),
    Feature("wind_speed", "weather", "wind_speed_10m", "wind_speed_10m", "m/s"),
    Feature(
        "wind_deg",
        "weather",
        "wind_direction_10m",
        "wind_direction_10m",
        "°",
    ),
    Feature("rain_mm", "weather", "precipitation", "rain", "mm"),
    Feature(
        "rain_prob",
        "weather",
        None,
        "precipitation_probability",
        "%",
    ),
    Feature(
        "uv_index",
        "air",
        "uv_index",
        "uv_index",
        "index",
        live_api="weather",
    ),
    Feature("aqi", "air", "us_aqi", "us_aqi", "index"),
    Feature("pm25", "air", "pm2_5", "pm2_5", "μg/m³"),
    Feature("pm10", "air", "pm10", "pm10", "μg/m³"),
    Feature("cloud_cover", "weather", "cloud_cover", "cloud_cover", "%"),
    Feature("dew_point", "weather", "dew_point_2m", "dew_point_2m", "°C"),
    Feature(
        "feels_like",
        "weather",
        "apparent_temperature",
        "apparent_temperature",
        "°C",
    ),
    Feature(
        "surface_pressure",
        "weather",
        "surface_pressure",
        "surface_pressure",
        "hPa",
    ),
    Feature(
        "shortwave_rad",
        "weather",
        "shortwave_radiation_instant",
        "shortwave_radiation_instant",
        "W/m²",
    ),
    Feature(
        "direct_rad",
        "weather",
        "direct_radiation",
        "direct_radiation",
        "W/m²",
    ),
    Feature(
        "diffuse_rad",
        "weather",
        "diffuse_radiation",
        "diffuse_radiation",
        "W/m²",
    ),
    Feature("wind_gust", "weather", "wind_gusts_10m", "wind_gusts_10m", "m/s"),
    Feature("weather_code", "weather", "weather_code", "weather_code", "wmo"),
    Feature("is_day", "weather", "is_day", "is_day", "flag"),
    Feature(
        "uv_clear_sky",
        "air",
        "uv_index_clear_sky",
        "uv_index_clear_sky",
        "index",
    ),
    Feature("no2", "air", "nitrogen_dioxide", "nitrogen_dioxide", "μg/m³"),
    Feature("co", "air", "carbon_monoxide", "carbon_monoxide", "μg/m³"),
    Feature("so2", "air", "sulphur_dioxide", "sulphur_dioxide", "μg/m³"),
    Feature("o3", "air", "ozone", "ozone", "μg/m³"),
    Feature("dust", "air", "dust", "dust", "μg/m³"),
    Feature(
        "aod",
        "air",
        "aerosol_optical_depth",
        "aerosol_optical_depth",
        "dimensionless",
    ),
]


def hist_fields(api: str) -> list[str]:
    return [f.hist_field for f in FEATURES if f.api == api and f.hist_field is not None]


def live_fields(api: str) -> list[str]:
    return [
        f.live_field
        for f in FEATURES
        if (f.live_api or f.api) == api and f.live_field is not None
    ]


def hist_rename() -> dict[str, str]:
    return {f.hist_field: f.column for f in FEATURES if f.hist_field is not None}


def live_rename() -> dict[str, str]:
    return {f.live_field: f.column for f in FEATURES if f.live_field is not None}


def expected_columns(mode: str) -> list[str]:
    if mode == "history":
        return [f.column for f in FEATURES if f.hist_field is not None]
    if mode == "live":
        return [f.column for f in FEATURES if f.live_field is not None]
    return [f.column for f in FEATURES]
