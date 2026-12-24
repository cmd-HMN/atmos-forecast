from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from model.core.data import FLOAT_LEVEL_TARGETS, KPI_TARGETS
from model.deep import (
    DeepEnsembleSeqModel,
    ResidualBiGRUSeqModel,
    ResidualDLinearGRNSeqModel,
    ResidualITransformerSeqModel,
    ResidualPatchTSTSeqModel,
    ResidualTimeMixerSeqModel,
    ResidualTSMixerSeqModel,
)
from model.registry import ModelRegistry
from model.registry.inference import predict_latest

torch = pytest.importorskip("torch")


def _synthetic_seq(n: int = 80, seq_len: int = 12, seed: int = 0) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    base_feats = [c.removeprefix("y_") for c in FLOAT_LEVEL_TARGETS]
    extra_feats = [f"feat_{i}" for i in range(9)]
    feature_cols = base_feats + extra_feats
    x = rng.normal(0.0, 1.0, size=(n, seq_len, len(feature_cols))).astype(np.float32)
    y_scaled = (x[:, -1, :7] * 0.8 + rng.normal(0.0, 0.2, size=(n, 7))).astype(
        np.float32
    )
    t_mean = np.array([150.0, 22.0, 65.0, 1.2, 2.2, 0.0, 0.0], dtype=np.float32)
    t_std = np.array([40.0, 8.0, 20.0, 1.5, 1.0, 1.5, 1.5], dtype=np.float32)
    y_raw = (y_scaled * t_std + t_mean).astype(np.float32)
    y_raining = (rng.random(n) < 0.25).astype(np.int64)
    y_rain_wet = np.where(
        y_raining == 1,
        np.log1p(rng.uniform(0.1, 4.0, size=n)),
        np.nan,
    ).astype(np.float32)
    times = np.array([f"2026-12-01T{i % 24:02d}:00:00+00:00" for i in range(n)])
    return {
        "X": x,
        "y_scaled": y_scaled,
        "y_raw": y_raw,
        "y_raining": y_raining,
        "y_rain_wet": y_rain_wet,
        "times": times,
        "feature_cols": np.array(feature_cols),
        "target_cols": np.array(FLOAT_LEVEL_TARGETS),
    }


def _tiny_cfg(tmp_path: Path) -> dict[str, Any]:
    return {
        "paths": {
            "processed_dir": str(tmp_path / "processed"),
            "models_dir": str(tmp_path / "models"),
        },
        "time": {"horizon_hours": 24, "seq_window_hours": 12},
        "models": {"deep": {"epochs": 2, "patience": 2, "batch_size": 32}},
        "bounds": {
            "aqi": [0.0, 500.0],
            "temp": [-5.0, 55.0],
            "humidity": [0.0, 100.0],
            "uv_index": [0.0, 15.0],
            "wind_speed": [0.0, 40.0],
            "wind_u": [-40.0, 40.0],
            "wind_v": [-40.0, 40.0],
            "rain_mm": [0.0, 200.0],
        },
    }


def test_deep_family_registered() -> None:
    keys = ModelRegistry.list_keys(family="deep")
    for expected in (
        "res_bigru_v1_seq",
        "patchtst_res_v2_seq",
        "itransformer_res_v3_seq",
        "dlinear_grn_v4_seq",
        "deep_ensemble_v5_seq",
        "tsmixer_res_v6_seq",
        "timemixer_res_v7_seq",
        "deep_ensemble_v6_seq",
    ):
        assert expected in keys


@pytest.mark.parametrize(
    "cls",
    [
        ResidualBiGRUSeqModel,
        ResidualPatchTSTSeqModel,
        ResidualITransformerSeqModel,
        ResidualDLinearGRNSeqModel,
        ResidualTSMixerSeqModel,
        ResidualTimeMixerSeqModel,
    ],
)
def test_single_seq_models_fit_predict_save_and_sanity(
    cls: type[ResidualBiGRUSeqModel], tmp_path: Path
) -> None:
    tr = _synthetic_seq(64, seed=1)
    va = _synthetic_seq(32, seed=2)
    te = _synthetic_seq(32, seed=3)
    cfg = _tiny_cfg(tmp_path)
    fcols = list(tr["feature_cols"])

    model = cls()
    model.fit(tr, va, fcols, cfg)
    metrics = model.evaluate({"train": tr, "val": va, "test": te}, fcols, cfg)
    assert set(KPI_TARGETS).issubset(metrics["test"].keys())

    saved = model.save(tmp_path / "models")
    assert saved.is_file()
    sanity = model.run_sanity_tests(te, fcols, cfg, saved_path=saved)
    assert all(sanity.values())


def test_cpu_adamw_skips_accelerator_health_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from model.deep.base_seq import _make_cpu_adamw

    calls: list[str] = []
    monkeypatch.setattr(
        torch.accelerator,
        "current_accelerator",
        lambda **_kw: calls.append("probed"),
    )
    adamw_cls = _make_cpu_adamw(torch)
    opt = adamw_cls([torch.nn.Parameter(torch.tensor([1.0]))], lr=1e-3)
    opt._accelerator_graph_capture_health_check()
    opt._cuda_graph_capture_health_check()
    assert calls == []


def test_deep_ensemble_and_predict_latest(tmp_path: Path) -> None:
    tr = _synthetic_seq(64, seed=10)
    va = _synthetic_seq(32, seed=11)
    te = _synthetic_seq(32, seed=12)
    cfg = _tiny_cfg(tmp_path)
    fcols = list(tr["feature_cols"])

    proc_dir = tmp_path / "processed"
    proc_dir.mkdir(parents=True)
    (proc_dir / "splits").mkdir()
    (proc_dir / "manifest.json").write_text(
        json.dumps({"feature_cols": fcols, "target_cols": FLOAT_LEVEL_TARGETS}),
        encoding="utf-8",
    )
    np.savez(
        proc_dir / "inference_seq.npz",
        X=te["X"][:24],
        times=te["times"][:24],
        feature_cols=te["feature_cols"],
    )

    ens = DeepEnsembleSeqModel()
    ens.fit(tr, va, fcols, cfg)
    saved = ens.save(tmp_path / "models")
    sanity = ens.run_sanity_tests(te, fcols, cfg, saved_path=saved)
    assert all(sanity.values())

    champ_meta = {
        "registry_key": ens.registry_key(),
        "family": "deep",
        "dataset_variant": "seq",
        "artifact_path": str(saved),
        "val_rmse_gain_pct": 16.0,
        "mean_rmse_gain_pct": 16.0,
    }
    (tmp_path / "models" / "deep" / "champion.json").write_text(
        json.dumps(champ_meta), encoding="utf-8"
    )
    out = predict_latest(cfg=cfg, family="deep", root=tmp_path, horizon_steps=24)
    assert out["family"] == "deep"
    assert out["registry_key"] == "deep_ensemble_v5_seq"
    assert len(out["hourly"]) == 24
    assert "y_aqi" in out["predictions"]
