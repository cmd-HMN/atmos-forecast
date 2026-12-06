from pathlib import Path

import pytest

from common.config import load_yaml_config
from common.eta import ETATracker
from common.exceptions import ConfigError, PipelineError
from common.jinja import ReadmeGenerator
from common.logging import log_exception, setup_logging


def test_load_yaml_config__valid_file__returns_dict(tmp_path: Path) -> None:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("paths:\n  raw_dir: dataset/raw\n", encoding="utf-8")
    loaded = load_yaml_config(cfg)
    assert loaded["paths"]["raw_dir"] == "dataset/raw"


def test_load_yaml_config__missing_file__raises_config_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="Configuration file not found"):
        load_yaml_config(tmp_path / "missing.yaml")


def test_load_yaml_config__invalid_yaml__raises_config_error(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("key: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_yaml_config(bad)


def test_eta_tracker__step_increments_and_formats_duration() -> None:
    tracker = ETATracker(total_steps=2, refresh_interval=0.05)
    assert tracker.eta_seconds() is None
    assert tracker.format_duration(None) == "--"
    assert tracker.format_duration(0.2) == "<1s"
    assert tracker.format_duration(65.0) == "1m 05s"
    with tracker.step("First step"):
        pass
    assert tracker.completed_steps == 1
    assert tracker.eta_seconds() is not None
    assert "elapsed" in tracker.status_label("Second step")


def test_eta_tracker__norich_mode_writes_plain_stdout(
    capsys: pytest.CaptureFixture[str],
) -> None:
    tracker = ETATracker(total_steps=2, use_rich=False)
    with tracker, tracker.step("Plain step"):
        pass
    captured = capsys.readouterr().out
    assert "[1/2" in captured
    assert "Plain step" in captured


def test_eta_tracker__invalid_total__raises_value_error() -> None:
    with pytest.raises(ValueError, match="total_steps"):
        ETATracker(total_steps=0)


def test_readme_generator__renders_template_to_disk(tmp_path: Path) -> None:
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir()
    (tpl_dir / "README.md.j2").write_text(
        "# {{ title }}\nRows: {{ rows }}", encoding="utf-8"
    )
    gen = ReadmeGenerator(tpl_dir)
    out = gen.render(
        "README.md.j2", {"title": "Report", "rows": 42}, tmp_path / "README.md"
    )
    assert out.read_text(encoding="utf-8") == "# Report\nRows: 42\n"


def test_readme_generator__missing_variable__raises_pipeline_error(
    tmp_path: Path,
) -> None:
    tpl_dir = tmp_path / "templates"
    tpl_dir.mkdir()
    (tpl_dir / "README.md.j2").write_text("# {{ missing_var }}", encoding="utf-8")
    gen = ReadmeGenerator(tpl_dir)
    with pytest.raises(PipelineError, match="Failed rendering template"):
        gen.render("README.md.j2", {}, tmp_path / "README.md")


def test_log_exception__captures_full_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("common.logging.LOG_DIR", tmp_path)
    logger = setup_logging("test_unit")
    try:
        raise ValueError("boom_root_cause")
    except ValueError as exc:
        tb = log_exception(logger, exc, context="unit_ctx")
    assert "boom_root_cause" in tb
    assert "ValueError" in tb
    log_text = (tmp_path / "test_unit.log").read_text(encoding="utf-8")
    assert "unit_ctx" in log_text
    assert "boom_root_cause" in log_text
