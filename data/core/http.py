from functools import lru_cache
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util import Retry

from data.core.exceptions import DataFetchError

__all__ = ["_common_params", "_get", "_reverse_name"]


def _build_session() -> requests.Session:
    s = requests.Session()
    retries = Retry(
        total=3,
        backoff_factor=0.5,
        status_forcelist=[429, 500, 502, 503, 504],
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retries)
    s.mount("http://", adapter)
    s.mount("https://", adapter)
    return s


_SESSION = _build_session()


def _sanitize_url(url: str, params: dict[str, Any] | None) -> str:
    req = requests.Request("GET", url, params={k: v for k, v in (params or {}).items() if k != "apikey"})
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


def _get(url: str, params: dict[str, Any] | None = None, timeout: int = 15) -> dict[str, Any]:
    try:
        r = _SESSION.get(url, params=params, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except (requests.RequestException, ValueError) as err:
        safe_url = _sanitize_url(url, params)
        raise DataFetchError(f"HTTP request failed for {safe_url}: {err}") from err


@lru_cache(maxsize=256)
def _reverse_name(lat: float, lon: float) -> str:
    url = "https://nominatim.openstreetmap.org/reverse"
    params = {"lat": float(lat), "lon": float(lon), "format": "jsonv2", "zoom": 10}
    headers = {"User-Agent": "atmos-weather/1.0", "Accept-Language": "en"}
    try:
        r = _SESSION.get(url, params=params, headers=headers, timeout=10)
        r.raise_for_status()
        addr = r.json().get("address", {})
        name = (
            addr.get("city")
            or addr.get("town")
            or addr.get("village")
            or addr.get("county")
            or addr.get("state")
            or r.json().get("name")
        )
        if name and name.endswith(" District"):
            name = name[:-9]
        return str(name) if name else "unknown"
    except Exception:
        return "unknown"
