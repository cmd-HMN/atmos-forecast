from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from api.state import ApiState
from tools.forecast import load_cached_prediction, write_family_prediction


def _sample_result(family: str, key: str) -> dict[str, Any]:
    return {
        "family": family,
        "registry_key": key,
        "dataset_variant": family,
        "issue_time_utc": "2026-12-25T18:00:00+00:00",
        "forecast_time_utc": "2026-12-26T18:00:00+00:00",
        "horizon_hours": 24,
        "predictions": {"y_aqi": 150.0, "y_temp": 18.5},
        "hourly": [
            {
                "issue_time_utc": "2026-12-25T18:00:00+00:00",
                "forecast_time_utc": "2026-12-26T18:00:00+00:00",
                "predictions": {"y_aqi": 150.0, "y_temp": 18.5},
            }
        ],
    }


def test_forecast_payload_serves_cached_prediction_without_live_inference(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pred_dir = tmp_path / "dataset" / "predictions"
    write_family_prediction(
        "hybrid",
        _sample_result("hybrid", "hybrid_k4_v1_hybrid"),
        predictions_dir=pred_dir,
    )
    champ_dir = tmp_path / "models" / "hybrid"
    champ_dir.mkdir(parents=True)
    (champ_dir / "champion.json").write_text(
        json.dumps(
            {
                "registry_key": "hybrid_k4_v1_hybrid",
                "family": "hybrid",
                "val_rmse_gain_pct": 18.74,
            }
        ),
        encoding="utf-8",
    )

    def _boom(**_: Any) -> dict[str, Any]:
        raise AssertionError("predict_latest should not be called on cache hit")

    monkeypatch.setattr("api.state.atmos_model.predict_latest", _boom)

    state = ApiState(root=tmp_path)
    out = state.forecast_payload(family="hybrid", hours=24)

    assert out["family"] == "hybrid"
    assert out["count"] == 1
    assert out["latest"]["model_key"] == "hybrid_k4_v1_hybrid"
    assert out["latest"]["predictions"]["y_aqi"] == 150.0


def test_forecast_payload_fallback_computes_and_caches_on_miss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(
        "api.state.atmos_model.predict_latest",
        lambda **_: _sample_result("gbdt", "gbdt_blend_v1_tab_raw"),
    )

    state = ApiState(root=tmp_path)
    out = state.forecast_payload(family="gbdt", hours=24)

    assert out["family"] == "gbdt"
    assert out["count"] == 1
    cached = load_cached_prediction("gbdt", predictions_dir=state.predictions_dir)
    assert cached is not None
    assert cached["registry_key"] == "gbdt_blend_v1_tab_raw"
