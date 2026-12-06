MIN_SPEED: float = 0.0
MAX_SPEED: float = 120.0
RAIN_THRESHOLD: float = 0.1
MIN_RAIN_MM: float = 0.0
MAX_RAIN_MM: float = 500.0
MIN_TEMP: float = -90.0
MAX_TEMP: float = 60.0
DEW_POINT_TOL: float = 0.5
MIN_HUMIDITY: float = 0.0
MAX_HUMIDITY: float = 100.0
MIN_CLOUD_COVER: float = 0.0
MAX_CLOUD_COVER: float = 100.0
MIN_WIND_DEG: float = 0.0
MAX_WIND_DEG: float = 360.0
MIN_PRESSURE: float = 950.0
MAX_PRESSURE: float = 1050.0
MIN_UV: float = 0.0
MAX_UV: float = 15.0
MIN_AQI: float = 0.0
MAX_AQI: float = 500.0
MIN_CONCENTRATION: float = 0.0
MIN_RADIATION: float = 0.0

CONC: list[str] = ["pm25", "pm10", "no2", "co", "so2", "o3", "dust", "aod"]
RAD: list[str] = ["shortwave_rad", "direct_rad", "diffuse_rad"]
AQ_COLS: list[str] = ["aqi", "pm25", "pm10", "no2", "co", "so2", "o3", "dust", "aod"]
WEATHER_COLS: list[str] = [
    "temp",
    "humidity",
    "pressure",
    "wind_speed",
    "shortwave_rad",
]
SKEWED_COLS: list[str] = [
    "rain_mm",
    "dust",
    "co",
    "pm10",
    "so2",
    "pm25",
    "no2",
    "aod",
    "wind_speed",
    "wind_gust",
]
SPIKE_COLS: list[str] = [
    "pm25",
    "pm10",
    "no2",
    "co",
    "so2",
    "o3",
    "aod",
    "dust",
    "temp",
    "pressure",
    "wind_speed",
]
TARGETS: list[str] = [
    "aqi",
    "temp",
    "rain_mm",
    "raining",
    "humidity",
    "uv_index",
    "wind_speed",
    "wind_deg",
]

YEAR_COLORS: list[str] = ["#1b3b5c", "#d95f02", "#1b9e77", "#7570b3", "#e7298a"]
MONTH_LABELS: list[str] = [
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
]
WEEKDAY_LABELS: list[str] = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SEASONS: list[str] = ["Winter (DJF)", "Spring (MAM)", "Summer (JJA)", "Autumn (SON)"]
