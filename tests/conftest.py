from datetime import UTC, datetime

import pytest


@pytest.fixture
def pinned_now(monkeypatch):
    fixed = datetime(2025, 6, 15, 12, 0, 0, tzinfo=UTC)

    class FrozenDatetime:
        @classmethod
        def now(cls, tz=None):
            return fixed

    monkeypatch.setattr("data.core.config.datetime", FrozenDatetime)
    return fixed
