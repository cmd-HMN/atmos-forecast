from __future__ import annotations

from typing import Any

import pytest

from tools.drift import tools as drift_tools


def _fake_run_models_factory(calls: list[dict[str, Any]]):
    def _fake(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        fam = kwargs.get("family")
        gain = {"baseline": 14.0, "statistical": 16.0, "deep": 16.5}.get(str(fam), 0.0)
        return {"champion": {"registry_key": f"{fam}_champ", "val_rmse_gain_pct": gain}}

    return _fake


def test_retrain_all_skips_deep_when_torch_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: False)
    monkeypatch.delenv("ATMOS_RETRAIN_DEEP", raising=False)

    out = drift_tools.trigger_extra_training(family="all", push=False, use_rich=False)

    assert [c["family"] for c in calls] == ["baseline", "statistical"]
    assert "deep" not in out["families"]
    assert out["champion"]["registry_key"] == "statistical_champ"


def test_retrain_all_includes_deep_when_forced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: True)
    monkeypatch.setenv("ATMOS_RETRAIN_DEEP", "1")

    out = drift_tools.trigger_extra_training(
        family="all", push=False, use_rich=False, device="cpu"
    )

    assert [c["family"] for c in calls] == ["baseline", "statistical", "deep"]
    assert calls[-1]["model_keys"] == drift_tools.DEEP_RETRAIN_KEYS
    assert all(c["device"] == "cpu" for c in calls)
    assert out["champion"]["registry_key"] == "deep_champ"


def test_retrain_all_includes_deep_by_default_when_torch_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: True)
    monkeypatch.delenv("ATMOS_RETRAIN_DEEP", raising=False)

    out = drift_tools.trigger_extra_training(family="all", push=False, use_rich=False)

    assert [c["family"] for c in calls] == ["baseline", "statistical", "deep"]
    assert out["champion"]["registry_key"] == "deep_champ"


def test_retrain_deep_can_be_disabled_by_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(drift_tools.atmos_model, "run_models", _fake_run_models_factory(calls))
    monkeypatch.setattr(drift_tools, "deep_available", lambda: True)
    monkeypatch.setenv("ATMOS_RETRAIN_DEEP", "0")

    drift_tools.trigger_extra_training(family="all", push=False, use_rich=False)

    assert [c["family"] for c in calls] == ["baseline", "statistical"]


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
