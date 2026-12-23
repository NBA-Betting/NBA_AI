from dataclasses import replace
from datetime import date, timedelta

import pytest

from src.predictions.rouse_features import (
    FEATURE_NAMES, PlayerCounts, TeamCounts, TeamGame, build_features,
)

DAY = date(2025, 1, 25)
BASE = TeamCounts(100, 100, 40, 10, 80, 10, 90, 10, 40, 20, 20)
ALT = TeamCounts(140, 120, 50, 20, 100, 20, 110, 20, 60, 30, 30)


def games(team, home):
    for i in range(10):
        a = PlayerCounts("A", 1200, 12, 6, 18 if home else 12, 1, True, i == 9)
        if home and i == 5:
            a = PlayerCounts("A", 0, 2, 0, 0, 0, False, True)
        b = PlayerCounts("B", 600, 6, 4, 6, 2, True, False)
        bench = tuple(PlayerCounts(p, 60, 0, 0, 0, 0, starter, False)
                      for p, starter in zip("CDEFGH", (True, True, i != 9 or not home,
                                                      home and i in (5, 6, 9), False, False)))
        roster = (b, *bench) if home and i == 6 else (a, b, *bench)
        yield TeamGame(f"{team}{i}", 2024, team, DAY - timedelta(days=(10 if home else 19)-i),
                       BASE if not home or i < 5 else ALT,
                       replace(BASE, points=90, possessions=110, fg_made=36,
                               defender_rebounds=30, rebound_chances=50) if home else BASE,
                       i < (6 if home else 4), roster)


def build(rows):
    return build_features(rows, season=2024, game_date=DAY, home_team="H", away_team="A")


def test_all_22_ordered_differences_from_counts():
    result = build(reversed([*games("H", True), *games("A", False)]))
    expected = {
        "net_rating_diff": 100 * 120 / 110 - 100 * 90 / 110,
        "win_pct_diff": .2,
        "efg_diff": (90 + .5 * 30) / 180 - 45 / 80,
        "opp_efg_diff": (36 + .5 * 10) / 80 - 45 / 80,
        "tov_rate_diff": 30 / 230 - .1,
        "oreb_rate_diff": .3 - .25,
        "dreb_rate_diff": .6 - .5,
        "ft_rate_diff": 50 / 180 - .25,
        "rest_days_diff": -7,
        "back_to_back_diff": 1,
        "games_last7_diff": 7,
        "top5_share_diff": (9600 + 6000 + 1800) / 19200 - 19800 / 21600,
        "top7_share_diff": 18600 / 19200 - 21000 / 21600,
        "rotation_size_diff": -.2,
        "minute_continuity_diff": 3600 / 8400 + 4800 / 10800 - 1,
        "starter_continuity_diff": -3 / 25,
        "rotation_volatility_diff": (2 / 9) * 1200 / 2160,
        "scoring_concentration_diff": (98**2 + 60**2) / 158**2 - (120**2 + 60**2) / 180**2,
        "usage_concentration_diff": (56**2 + 60**2) / 116**2 - (70**2 + 60**2) / 130**2,
        "weighted_ppa_diff": 2 / 3,
        "weighted_absence_diff": (1200 / 2160) / 4,
        "weighted_participation_diff": -(1200 / 2160) / 4,
    }
    assert result is not None
    assert tuple(result) == FEATURE_NAMES == tuple(expected)
    assert result == pytest.approx(expected)


def test_adapted_reuses_exact_projection_without_excluded_counts():
    from src.predictions.rouse_features import ADAPTED_FEATURE_NAMES, build_adapted_features

    names = tuple(f"{key}_diff" for key in (
        "win_pct", "efg", "opp_efg", "ft_rate", "rest_days", "back_to_back", "games_last7",
        "top5_share", "top7_share", "rotation_size", "minute_continuity", "starter_continuity",
        "rotation_volatility", "scoring_concentration", "weighted_participation",
    ))
    assert ADAPTED_FEATURE_NAMES == names
    rows = [*games("H", True), *games("A", False)]
    full = build(rows)

    def reduce(counts):
        return TeamCounts(counts.points, None, counts.fg_made, counts.three_made,
                          counts.fg_attempts, None, None, None, None, None, counts.ft_attempts)

    stripped = [replace(g, offense=reduce(g.offense), opponent=reduce(g.opponent), players=tuple(
        replace(p, shot_attempts=None, shot_attempt_points=None, turnovers=None, missed=None)
        for p in g.players)) for g in rows]
    def adapted(history):
        return build_adapted_features(history, season=2024, game_date=DAY, home_team="H", away_team="A")

    assert adapted(stripped) == tuple(full[name] for name in names)
    assert adapted(stripped[1:]) is None
    assert adapted([*stripped[:-1], replace(stripped[-1], players=None)]) is None


def test_prior_only_and_ten_games_on_each_side():
    home, away = list(games("H", True)), list(games("A", False))
    extra = [replace(home[0], game_id="target", game_date=DAY, players=None),
             replace(home[0], game_id="future", game_date=DAY + timedelta(days=1)),
             replace(home[0], game_id="old", season=2023),
             replace(home[0], game_id="unrelated", team="X")]
    assert build([*home, *away, *extra]) == build([*home, *away])
    assert build([*home[1:], *away, *extra]) is None
    assert build([*home, *away[1:]]) is None
    with pytest.raises(ValueError, match="same date"):
        build([*home, *away, replace(home[0], game_id="duplicate-date")])


@pytest.mark.parametrize("damage", ["roster", "seconds", "starter", "missed", "player_attempts",
                                    "team_attempts", "possessions", "zero_denominator"])
def test_unverified_data_is_not_zero_filled(damage):
    home, away = list(games("H", True)), list(games("A", False))
    if damage == "roster":
        home[-1] = replace(home[-1], players=None)
    elif damage in {"team_attempts", "possessions", "zero_denominator"}:
        field = "shot_attempts" if damage == "team_attempts" else "possessions"
        home = [replace(g, offense=replace(g.offense, **{field: 0 if damage == "zero_denominator" else None}))
                for g in home]
    else:
        index = 5 if damage == "missed" else 9
        roster = home[index].players
        field = "shot_attempts" if damage == "player_attempts" else damage
        home[index] = replace(home[index], players=(replace(roster[0], **{field: None}), *roster[1:]))
    assert build([*home, *away]) is None


def test_twenty_game_roles_ignore_old_rosters_and_players_not_on_latest_roster():
    home, away = list(games("H", True)), list(games("A", False))
    old = [replace(home[0], game_id=f"older{i}", game_date=DAY - timedelta(days=11+i),
                   players=(PlayerCounts("A", 2400, None, None, None, None, None, None),
                            PlayerCounts("departed", 7200, None, None, None, None, None, None)))
           for i in range(10)]
    oldest = replace(old[0], game_id="outside20", game_date=DAY - timedelta(days=21), players=None)
    result = build([*home, *away, *old, oldest])
    role = (8 * 1200 + 10 * 2400) / 18
    assert result["weighted_absence_diff"] == pytest.approx(role / (role + 960) / 4)
    assert result["weighted_participation_diff"] == pytest.approx(-role / (role + 960) / 4)
    assert result["top5_share_diff"] == pytest.approx(build([*home, *away])["top5_share_diff"])
    assert result["win_pct_diff"] == pytest.approx(17 / 21 - .4)


def test_observed_zero_attempts_and_positive_seconds_with_unknown_missed_flag():
    def without_attempts(team, home):
        for game in games(team, home):
            yield replace(game, players=tuple(
                replace(p, shot_attempts=0, shot_attempt_points=0, missed=None if p.seconds else p.missed)
                for p in game.players
            ))

    result = build([*without_attempts("H", True), *without_attempts("A", False)])
    assert result is not None
    assert result["weighted_ppa_diff"] == 0
    assert result["weighted_absence_diff"] == pytest.approx((1200 / 2160) / 4)
