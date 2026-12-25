from __future__ import annotations

from typing import Any

import pytest

from tools.drift import tools as drift_tools


def _fake_run_models_factory(
    calls: list[dict[str, Any]],
    gains: dict[str, float] | None = None,
):
    score_map = gains or {
        "baseline": 14.0,
        "statistical": 16.0,
        "gbdt": 16.6,
        "deep": 16.5,
        "hybrid": 18.6,
    }

    def _fake(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        fam = str(kwargs.get("family"))
        gain = score_map.get(fam, 0.0)
        return {
            "champion": {
                "registry_key": f"{fam}_champ",
                "family": fam,
                "val_rmse_gain_pct": gain,
            }
        }

    return _fake


def test_retrain_all_skips_deep_when_torch_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: False)
    monkeypatch.setattr(drift_tools, "gbdt_available", lambda: True)
    monkeypatch.delenv("ATMOS_RETRAIN_DEEP", raising=False)
    monkeypatch.delenv("ATMOS_RETRAIN_HYBRID", raising=False)

    out = drift_tools.trigger_extra_training(family="all", push=False, use_rich=False)

    assert [c["family"] for c in calls] == ["baseline", "statistical", "gbdt", "hybrid"]
    assert "deep" not in out["families"]
    assert calls[-1]["model_keys"] == ["hybrid_cpu5_v1_hybrid"]
    assert out["champion"]["registry_key"] == "hybrid_champ"
    assert out["selected_strategy"] == "hybrid"


def test_retrain_all_includes_deep_when_forced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: True)
    monkeypatch.setattr(drift_tools, "gbdt_available", lambda: True)
    monkeypatch.setenv("ATMOS_RETRAIN_DEEP", "1")
    monkeypatch.delenv("ATMOS_RETRAIN_HYBRID", raising=False)

    out = drift_tools.trigger_extra_training(
        family="all", push=False, use_rich=False, device="cpu"
    )

    assert [c["family"] for c in calls] == [
        "baseline",
        "statistical",
        "gbdt",
        "deep",
        "hybrid",
    ]
    assert calls[3]["model_keys"] == drift_tools.DEEP_RETRAIN_KEYS
    assert calls[4]["model_keys"] == drift_tools.HYBRID_RETRAIN_KEYS
    assert all(c["device"] == "cpu" for c in calls)
    assert out["champion"]["registry_key"] == "hybrid_champ"


def test_retrain_deep_can_be_disabled_by_env_for_hf_spaces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: True)
    monkeypatch.setattr(drift_tools, "gbdt_available", lambda: True)
    monkeypatch.setenv("ATMOS_RETRAIN_DEEP", "0")
    monkeypatch.delenv("ATMOS_RETRAIN_HYBRID", raising=False)

    out = drift_tools.trigger_extra_training(
        family="all", push=False, use_rich=False, drift_severity="high"
    )

    assert [c["family"] for c in calls] == ["baseline", "statistical", "gbdt", "hybrid"]
    assert calls[-1]["model_keys"] == drift_tools.HYBRID_HIGH_DRIFT_KEYS
    assert out["selected_strategy"] == "hybrid"


def test_high_drift_picks_single_model_when_hybrid_trails_on_val(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    gains = {
        "baseline": 13.0,
        "statistical": 15.0,
        "gbdt": 17.2,
        "hybrid": 16.1,
    }
    monkeypatch.setattr(
        drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls, gains=gains)
    )
    monkeypatch.setattr(drift_tools, "deep_available", lambda: True)
    monkeypatch.setattr(drift_tools, "gbdt_available", lambda: True)
    monkeypatch.setenv("ATMOS_RETRAIN_DEEP", "0")

    out = drift_tools.trigger_extra_training(
        family="all", push=False, use_rich=False, drift_severity="high"
    )

    assert out["champion"]["registry_key"] == "gbdt_champ"
    assert out["selected_family"] == "gbdt"
    assert out["selected_strategy"] == "single_model"


def test_auto_family_skips_deep_without_torch(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    import json

    from model.registry import inference

    for fam, gain in (("baseline", 14.0), ("statistical", 15.0), ("deep", 99.0)):
        d = tmp_path / fam
        d.mkdir()
        (d / "champion.json").write_text(
            json.dumps({"val_rmse_gain_pct": gain}), encoding="utf-8"
        )

    monkeypatch.setattr(inference, "deep_available", lambda: False)
    assert inference._resolve_champion_family(tmp_path, "auto") == "statistical"

    monkeypatch.setattr(inference, "deep_available", lambda: True)
    assert inference._resolve_champion_family(tmp_path, "auto") == "deep"
