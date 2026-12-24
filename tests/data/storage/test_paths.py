import pandas as pd
import pytest

from data.storage.paths import (
    _format_name,
    append_live_csv,
    get_live_path,
    purge_stale_location_files,
    save_csv,
)


@pytest.mark.parametrize(
    ("raw_name", "expected_slug"),
    [
        ("New York", "new_york"),
        ("São Paulo!", "são_paulo_"),
        ("  TOKYO-CITY_123  ", "tokyo-city_123"),
        ("???", "___"),
    ],
    ids=[
        "spaces",
        "unicode_and_punctuation",
        "casing_and_trim",
        "all_special",
    ],
)
def test_format_name__various_inputs__returns_clean_slug(raw_name, expected_slug):
    assert _format_name(raw_name) == expected_slug


def test_save_csv__missing_parent_directories__creates_parents_and_writes_file(
    tmp_path,
):
    target = tmp_path / "deep" / "nested" / "dir" / "output.csv"
    df = pd.DataFrame({"time": ["2024-01-01"], "temp": [22.0]})
    save_csv(df, target)
    assert target.exists()
    loaded = pd.read_csv(target)
    assert len(loaded) == 1
    assert loaded["temp"].iloc[0] == 22.0


def test_append_live_csv__new_record__appends_row(tmp_path):
    target = tmp_path / "live.csv"
    df1 = pd.DataFrame({"time": ["2024-01-01T00:00:00"], "temp": [20.0]})
    df2 = pd.DataFrame({"time": ["2024-01-01T01:00:00"], "temp": [21.0]})
    append_live_csv(df1, target)
    result = append_live_csv(df2, target)
    assert len(result) == 2
    assert result["temp"].tolist() == [20.0, 21.0]


def test_append_live_csv__duplicate_timestamp__keeps_latest_row(tmp_path):
    target = tmp_path / "live.csv"
    df1 = pd.DataFrame({"time": ["2024-01-01T00:00:00"], "temp": [20.0]})
    df2 = pd.DataFrame({"time": ["2024-01-01T00:00:00"], "temp": [25.0]})
    append_live_csv(df1, target)
    result = append_live_csv(df2, target)
    assert len(result) == 1
    assert result["temp"].iloc[0] == 25.0


def test_get_live_path__with_date__uses_hourly_live_date_format(tmp_path):
    path = get_live_path("Lahore", date_str="2026-11-23", base_dir=tmp_path)
    assert path == tmp_path / "live" / "lahore_hourly_live_2026-11-23.csv"


def test_purge_stale_location_files__removes_other_locations(tmp_path):
    keep = tmp_path / "lahore_hourly_live_2026-12-24.csv"
    stale = tmp_path / "punjab_hourly_live_2026-12-24.csv"
    keep.write_text("time\n", encoding="utf-8")
    stale.write_text("time\n", encoding="utf-8")

    removed = purge_stale_location_files(tmp_path, "Lahore")

    assert removed == [stale]
    assert keep.exists()
    assert not stale.exists()
