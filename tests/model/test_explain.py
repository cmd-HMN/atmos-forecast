from __future__ import annotations

import json
from pathlib import Path

from atmos import model as atmos_model
from model.explain import run_explain
from tests.model.test_inference import _build_fixture_workspace


def test_run_explain__generates_shap_lime_json_and_plots(tmp_path: Path) -> None:
    cfg = _build_fixture_workspace(tmp_path)
    out = run_explain(
        cfg=cfg,
        root=tmp_path,
        assets_dir=tmp_path / "assets",
        explain_dir=tmp_path / "explain",
        shap_sample_size=10,
        lime_num_samples=200,
        top_k=5,
        skip_plots=False,
    )
    assert out["model_key"] == "linear_v4_tab_scaled"
    shap_path = Path(out["shap_path"])
    lime_path = Path(out["lime_path"])
    assert shap_path.is_file()
    assert lime_path.is_file()

    shap_data = json.loads(shap_path.read_text(encoding="utf-8"))
    lime_data = json.loads(lime_path.read_text(encoding="utf-8"))
    assert "y_aqi" in shap_data["targets"]
    assert shap_data["targets"]["y_aqi"]["explainer"] == "LinearExplainer"
    assert len(shap_data["targets"]["y_aqi"]["global_top"]) == 5
    assert len(lime_data["agreement"]) == 6

    for plot_path in out["plots"].values():
        assert Path(plot_path).is_file()


def test_atmos_model_exposes_run_explain() -> None:
    assert callable(atmos_model.run_explain)
