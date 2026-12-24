from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from tools.common import (
    AgentCallRecord,
    DriftEvent,
    ForecastRecord,
    WeatherReportRecord,
    append_forecasts,
    log_agent_call,
    log_drift_event,
    save_alert_record,
    save_report_record,
)


def _seed_workspace(root: Path) -> None:
    ledger = root / "dataset" / "ledger"
    append_forecasts(
        [
            ForecastRecord(
                issue_time_utc="2026-12-18T12:00:00Z",
                forecast_time_utc="2026-12-19T12:00:00Z",
                metric="y_aqi",
                forecast=185.5,
                model_key="linear_v4_tab_scaled",
            ),
            ForecastRecord(
                issue_time_utc="2026-12-18T12:00:00Z",
                forecast_time_utc="2026-12-19T12:00:00Z",
                metric="y_temp",
                forecast=16.2,
                model_key="linear_v4_tab_scaled",
            ),
        ],
        base_dir=ledger,
    )
    save_alert_record(
        {"metric": "aqi", "severity": "ADVISORY", "value": 185.5},
        base_dir=ledger,
    )
    log_drift_event(
        DriftEvent(
            time_utc="2026-12-18T12:00:00Z",
            metric="y_aqi",
            drift_type="model_drift",
            score=1.45,
            threshold=1.35,
            action_taken="trigger_retrain",
        ),
        base_dir=ledger,
    )
    log_agent_call(
        AgentCallRecord(
            time_utc="2026-12-18T12:00:00Z",
            agent_name="report",
            provider="groq:fallback",
            prompt="p",
            response="fallback",
            latency_ms=42.0,
            status="fallback",
            error="timeout",
        ),
        base_dir=ledger,
    )
    save_report_record(
        WeatherReportRecord(
            time_utc="2026-12-18T12:00:00Z",
            trigger="daily",
            headline="Lahore Outlook",
            markdown_body="# Lahore Outlook\nClear.",
            alert_count=1,
            metrics_included=["aqi", "temp"],
        ),
        base_dir=ledger,
    )

    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "README.md").write_text(
        "# Lahore Outlook\nClear.\n", encoding="utf-8"
    )
    (root / "reports" / "latest_forecast.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    (root / "models" / "baseline").mkdir(parents=True, exist_ok=True)
    (root / "models" / "baseline" / "champion.json").write_text(
        json.dumps(
            {
                "registry_key": "linear_v4_tab_scaled",
                "mean_rmse_gain_pct": 14.05,
            }
        ),
        encoding="utf-8",
    )
    (root / "models" / "statistical").mkdir(parents=True, exist_ok=True)
    (root / "models" / "statistical" / "champion.json").write_text(
        json.dumps(
            {
                "registry_key": "fourier_ols_v1_series",
                "mean_rmse_gain_pct": 12.63,
            }
        ),
        encoding="utf-8",
    )
    (root / "models" / "explain").mkdir(parents=True, exist_ok=True)
    (root / "models" / "explain" / "shap_linear_v4_tab_scaled.json").write_text(
        json.dumps({"model_key": "linear_v4_tab_scaled", "targets": {}}),
        encoding="utf-8",
    )
    (root / "assets" / "model").mkdir(parents=True, exist_ok=True)
    (root / "assets" / "model" / "shap_global_importance.png").write_bytes(b"png")


def test_read_endpoints_serve_seeded_data(tmp_path: Path) -> None:
    _seed_workspace(tmp_path)
    app = create_app(root=tmp_path, bootstrap=False)
    client = TestClient(app)

    assert client.get("/").status_code == 200

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["champion"] == "linear_v4_tab_scaled"
    assert health.json()["families"]["statistical"] == "fourier_ols_v1_series"

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    assert set(models_res.json()["available_families"]) == {"baseline", "statistical"}

    fc = client.get("/api/forecast")
    assert fc.status_code == 200
    assert fc.json()["count"] == 1
    assert fc.json()["latest"]["predictions"]["y_aqi"] == 185.5

    rep = client.get("/api/report")
    assert rep.status_code == 200
    assert "Lahore Outlook" in rep.json()["markdown"]
    assert rep.json()["has_chart"] is True

    chart = client.get("/api/report/chart")
    assert chart.status_code == 200
    assert chart.headers["content-type"] == "image/png"

    alerts = client.get("/api/alerts")
    assert alerts.status_code == 200
    assert alerts.json()["count"] == 1

    drift = client.get("/api/drift")
    assert drift.status_code == 200
    assert drift.json()["drift_count"] == 1
    assert drift.json()["failed_agent_call_count"] == 1

    insights = client.get("/api/insights")
    assert insights.status_code == 200
    assert insights.json()["shap"]["model_key"] == "linear_v4_tab_scaled"
    assert "/assets/model/shap_global_importance.png" in insights.json()["model_charts"]


def test_trigger_endpoints_auth_and_background_execution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed_workspace(tmp_path)
    app = create_app(root=tmp_path, bootstrap=False)
    client = TestClient(app)

    monkeypatch.delenv("CRON_SECRET", raising=False)
    assert client.post("/api/trigger/hourly").status_code == 503

    monkeypatch.setenv("CRON_SECRET", "top-secret-token")
    assert client.post("/api/trigger/hourly").status_code == 401
    assert (
        client.post("/api/trigger/hourly", headers={"X-API-Key": "wrong"}).status_code
        == 401
    )

    called: list[tuple[str, bool]] = []
    monkeypatch.setattr(
        "api.routes.trigger._execute_pipeline",
        lambda _state, trig, retrain: called.append((trig, retrain)),
    )

    r1 = client.post("/api/trigger/hourly", headers={"X-API-Key": "top-secret-token"})
    assert r1.status_code == 202
    assert r1.json()["retrain_on_drift"] is False

    r2 = client.post("/api/trigger/daily", headers={"X-API-Key": "top-secret-token"})
    assert r2.status_code == 202
    assert r2.json()["retrain_on_drift"] is True
    assert called == [("hourly", False), ("daily", True)]


def test_sync_reports_to_github(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from api.github_sync import sync_reports_to_github

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    (reports_dir / "README.md").write_text("# Daily Report\n", encoding="utf-8")
    (reports_dir / "latest_forecast.png").write_bytes(b"\x89PNG\r\n\x1a\n")

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    assert sync_reports_to_github(reports_dir) is False

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_test_token")
    calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, payload: dict[str, object]) -> None:
            self._payload = payload

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return self._payload

    def _fake_get(url: str, **_kwargs: object) -> _FakeResp:
        calls.append(("GET", url))
        if "/git/ref/" in url:
            return _FakeResp({"object": {"sha": "head123"}})
        return _FakeResp({"tree": {"sha": "tree123"}})

    def _fake_post(url: str, **_kwargs: object) -> _FakeResp:
        calls.append(("POST", url))
        if "/git/blobs" in url:
            return _FakeResp({"sha": "blob123"})
        if "/git/trees" in url:
            return _FakeResp({"sha": "newtree123"})
        return _FakeResp({"sha": "newcommit123"})

    def _fake_patch(url: str, **_kwargs: object) -> _FakeResp:
        calls.append(("PATCH", url))
        return _FakeResp({"object": {"sha": "newcommit123"}})

    monkeypatch.setattr("api.github_sync.requests.get", _fake_get)
    monkeypatch.setattr("api.github_sync.requests.post", _fake_post)
    monkeypatch.setattr("api.github_sync.requests.patch", _fake_patch)

    assert sync_reports_to_github(reports_dir) is True
    assert [m for m, _ in calls] == ["GET", "GET", "POST", "POST", "POST", "POST", "PATCH"]


def test_forecast_family_validation_blocks_path_traversal(tmp_path: Path) -> None:
    _seed_workspace(tmp_path)
    app = create_app(root=tmp_path, bootstrap=False)
    client = TestClient(app)

    r_bad = client.get("/api/forecast", params={"family": "../../etc"})
    assert r_bad.status_code == 422

    r_invalid = client.get("/api/forecast", params={"family": "unknown_family"})
    assert r_invalid.status_code == 422

    r_missing = client.get("/api/forecast", params={"family": "deep"})
    assert r_missing.status_code == 404
    assert str(tmp_path) not in r_missing.json()["detail"]


def test_default_cors_allows_dashboard_origins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("ALLOWED_ORIGINS", raising=False)
    app = create_app(root=tmp_path, bootstrap=False)
    client = TestClient(app)

    for origin in (
        "https://weather.hafiz0muhmmadnoro.site",
        "http://localhost:5173",
    ):
        response = client.options(
            "/api/health",
            headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
            },
        )
        assert response.status_code == 200
        assert response.headers["access-control-allow-origin"] == origin
