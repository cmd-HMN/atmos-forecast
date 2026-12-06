import concurrent.futures

import pytest
import requests
from requests.adapters import HTTPAdapter

from data.core.exceptions import DataFetchError
from data.core.http import _SESSION, _get, _get_session, _reverse_name


def test_get__successful_request__returns_parsed_json(monkeypatch):
    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"status": "ok", "hourly": {"temp": [25.0]}}

    monkeypatch.setattr(_SESSION, "get", lambda *args, **kwargs: FakeResponse())
    result = _get("https://example.com/api", {"param": "val"})
    assert result == {"status": "ok", "hourly": {"temp": [25.0]}}


def test_get__server_error__raises_data_fetch_error(monkeypatch):
    def fake_fail(*args, **kwargs):
        raise requests.HTTPError("500 Internal Server Error")

    monkeypatch.setattr(_SESSION, "get", fake_fail)
    with pytest.raises(DataFetchError, match="HTTP request failed"):
        _get("https://example.com/api")


def test_get__timeout__raises_data_fetch_error(monkeypatch):
    def fake_timeout(*args, **kwargs):
        raise requests.Timeout("Connection timed out")

    monkeypatch.setattr(_SESSION, "get", fake_timeout)
    with pytest.raises(DataFetchError, match="HTTP request failed"):
        _get("https://example.com/api")


def test_build_session__retry_status_forcelist__covers_429_and_5xx():
    adapter = _SESSION.adapters["https://"]
    assert isinstance(adapter, HTTPAdapter)
    forcelist = adapter.max_retries.status_forcelist
    for status in [429, 500, 502, 503, 504]:
        assert status in forcelist


def test_get__on_failure_with_api_key__does_not_expose_key_in_exception(
    monkeypatch, caplog
):
    secret_key = "super-secret-key-12345"

    def fake_fail(*args, **kwargs):
        raise requests.HTTPError("401 Unauthorized")

    monkeypatch.setattr(_SESSION, "get", fake_fail)
    with pytest.raises(DataFetchError) as exc_info:
        _get("https://example.com/api", {"apikey": secret_key, "data": "1"})

    assert secret_key not in str(exc_info.value)
    assert secret_key not in caplog.text


def test_reverse_name__empty_or_failed_response__returns_unknown(monkeypatch):
    def fake_fail(*args, **kwargs):
        raise requests.RequestException("Network error")

    monkeypatch.setattr(_SESSION, "get", fake_fail)
    name = _reverse_name(99.999, 99.999)
    assert name == "unknown"


def test_build_session__retry_policy__uses_resilient_retries_and_backoff():
    adapter = _SESSION.adapters["https://"]
    assert isinstance(adapter, HTTPAdapter)
    retries = adapter.max_retries
    assert retries.total == 5
    assert retries.connect == 5
    assert retries.read == 5
    assert retries.backoff_factor == 2.0


def test_get_session__worker_threads__use_isolated_sessions():
    assert _get_session() is _SESSION
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
        s1, s2 = ex.submit(_get_session).result(), ex.submit(_get_session).result()
    assert s1 is not _SESSION
    assert s2 is not _SESSION
