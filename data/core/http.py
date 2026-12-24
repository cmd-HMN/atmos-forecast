import threading
from functools import lru_cache
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from data.core.exceptions import DataFetchError

__all__ = ["_common_params", "_get", "_reverse_name", "resolve_location_name"]


def _build_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=2.0,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


_SESSION = _build_session()
_THREAD_LOCAL = threading.local()


def _get_session() -> requests.Session:
    if threading.current_thread() is threading.main_thread():
        return _SESSION
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = _build_session()
        _THREAD_LOCAL.session = sess
    return sess


def _sanitize_url(url: str, params: dict[str, Any] | None) -> str:
    cleaned = {k: v for k, v in (params or {}).items() if k != "apikey"}
    req = requests.Request("GET", url, params=cleaned)
    return req.prepare().url or url


def _common_params(lat: float, lon: float, tz: str, key: str = "") -> dict[str, Any]:
    params: dict[str, Any] = {
        "latitude": float(lat),
        "longitude": float(lon),
        "timezone": tz,
    }
    if key:
        params["apikey"] = key
    return params


def _get(
    url: str, params: dict[str, Any] | None = None, timeout: int = 30
) -> dict[str, Any]:
    try:
        r = _get_session().get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError) as err:
        safe_url = _sanitize_url(url, params)
        msg = f"HTTP request failed for {safe_url}: {err}"
        raise DataFetchError(msg) from err


def _extract_name(addr: dict[str, Any], raw: dict[str, Any]) -> str:
    name = (
        addr.get("city")
        or addr.get("town")
        or addr.get("village")
        or addr.get("county")
        or addr.get("state")
        or raw.get("name")
    )
    if name and name.endswith(" District"):
        name = name[:-9]
    return str(name) if name else "unknown"


@lru_cache(maxsize=256)
def _reverse_name(lat: float, lon: float) -> str:
    url = "https://nominatim.openstreetmap.org/reverse"
    params = {
        "lat": float(lat),
        "lon": float(lon),
        "format": "jsonv2",
        "zoom": 10,
    }
    headers = {"User-Agent": "atmos-weather/1.0", "Accept-Language": "en"}
    try:
        r = _get_session().get(url, params=params, headers=headers, timeout=15)
        r.raise_for_status()
        data = r.json()
        return _extract_name(data.get("address", {}), data)
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return "unknown"


_COORD_TOL = 1e-4


def resolve_location_name(
    cfg_location: dict[str, object] | None,
    lat: float,
    lon: float,
) -> str:
    loc = cfg_location or {}
    cfg_name = str(loc.get("name") or "").strip()
    if cfg_name and cfg_name.lower() != "unknown":
        try:
            same_lat = abs(float(loc["lat"]) - float(lat)) <= _COORD_TOL  # type: ignore[arg-type]
            same_lon = abs(float(loc["lon"]) - float(lon)) <= _COORD_TOL  # type: ignore[arg-type]
        except (KeyError, TypeError, ValueError):
            same_lat = same_lon = False
        if same_lat and same_lon:
            return cfg_name
    return _reverse_name(lat, lon)
