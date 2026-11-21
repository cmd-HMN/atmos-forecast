from data.scheme.schema import (
    expected_columns,
    hist_fields,
    hist_rename,
    live_rename,
)


def test_hist_rename__unique_keys_and_values__no_duplicates():
    mapping = hist_rename()
    assert len(mapping.keys()) == len(set(mapping.keys()))
    assert len(mapping.values()) == len(set(mapping.values()))


def test_live_rename__unique_keys_and_values__no_duplicates():
    mapping = live_rename()
    assert len(mapping.keys()) == len(set(mapping.keys()))
    assert len(mapping.values()) == len(set(mapping.values()))


def test_expected_columns__live_vs_history__differ_only_by_rain_prob():
    hist_cols = set(expected_columns("history"))
    live_cols = set(expected_columns("live"))
    assert live_cols - hist_cols == {"rain_prob"}
    assert hist_cols - live_cols == set()


def test_hist_fields__archive_weather_and_air__never_requests_visibility():
    w_fields = hist_fields("weather")
    a_fields = hist_fields("air")
    assert "visibility" not in w_fields
    assert "visibility" not in a_fields
