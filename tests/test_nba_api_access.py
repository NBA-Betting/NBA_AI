"""
NBA endpoint access.

NBA's bot filter rejects outdated browser identities: cdn.nba.com answers
403 HTML (nba_api then fails with JSONDecodeError) and stats.nba.com hangs
until timeout. Every NBA request must send the configured headers, which
carry a current Firefox User-Agent and an nba.com Referer.

The live checks hit the real endpoints and run only with NBA_LIVE_TESTS=1:
    NBA_LIVE_TESTS=1 pytest tests/test_nba_api_access.py
When they fail with 403 or a timeout, bump the User-Agents in config.yaml.
"""

import os
import re

import pytest

from src.config import config

HEADER_SETS = ("pbp_live_headers", "pbp_stats_headers", "schedule_headers")
FINISHED_GAME = "0022601226"  # LAC vs HOU, 2026-12-11
MIN_FIREFOX = 150  # older versions are rejected (nba_api PR #716)


@pytest.mark.unit
@pytest.mark.parametrize("name", HEADER_SETS)
def test_nba_headers_use_a_current_browser_identity(name):
    headers = config["nba_api"][name]
    version = re.search(r"Firefox/(\d+)", headers["User-Agent"])
    assert version and int(version.group(1)) >= MIN_FIREFOX
    assert "nba.com" in headers["Referer"]


@pytest.mark.unit
def test_stats_calls_send_the_configured_headers(monkeypatch):
    """nba_api's own default stats headers hang on stats.nba.com."""
    from src.database_updater import boxscores

    sent = []

    class Endpoint:
        def __init__(self, **kwargs):
            sent.append(kwargs.get("headers"))

        def get_dict(self):
            raise RuntimeError("timeout")  # transient: retried once

    monkeypatch.setattr(boxscores, "BoxScoreTraditionalV3", Endpoint)
    monkeypatch.setattr(boxscores.time, "sleep", lambda _: None)
    with pytest.raises(RuntimeError):
        boxscores.get_boxscore_with_fallback(FINISHED_GAME)
    assert sent == [config["nba_api"]["pbp_stats_headers"]] * 2


live = pytest.mark.skipif(
    os.environ.get("NBA_LIVE_TESTS") != "1", reason="set NBA_LIVE_TESTS=1"
)


@live
def test_live_boxscore_reports_a_finished_game():
    from src.database_updater.schedule import _fetch_game_status

    status, _ = _fetch_game_status(FINISHED_GAME)
    assert status == 3


@live
def test_live_play_by_play_is_reachable():
    from src.database_updater.pbp import get_pbp

    data = get_pbp([FINISHED_GAME], pbp_endpoint="live")
    assert data.get(FINISHED_GAME)


@live
def test_stats_boxscore_is_reachable():
    from src.database_updater.boxscores import get_boxscore_with_fallback

    players, teams = get_boxscore_with_fallback(FINISHED_GAME)
    assert players and len(teams) == 2


@live
def test_schedule_is_reachable():
    from src.database_updater.schedule import fetch_schedule
    from src.utils import determine_current_season

    assert fetch_schedule(determine_current_season())
