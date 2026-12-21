"""Pure regular-season pregame features for Rouse's selected team_players model.

Definitions adapted from Kevin Rouse's nba-game-predictor, revision
f429b5e8b22d33162721a92d6e1280ed2baee6bf. The MIT notice below covers
upstream code and analysis, not third-party data or historical assignments.

SQL adapter contract: supply the complete sequence of prior regular-season
team-games already released at the cutoff, using league game dates and
starting-year season labels. Do not drop games with unknown stats or omit
unverified player rows from a supposedly complete roster. This module cannot
verify release time, schedule completeness, or source-column equivalence.
"""

# MIT License
# Copyright (c) 2026 Kevin Rouse
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from math import isfinite
from typing import TypeVar

FEATURE_NAMES = tuple(f"{name}_diff" for name in (
    "net_rating", "win_pct", "efg", "opp_efg", "tov_rate", "oreb_rate", "dreb_rate", "ft_rate",
    "rest_days", "back_to_back", "games_last7", "top5_share", "top7_share", "rotation_size",
    "minute_continuity", "starter_continuity", "rotation_volatility", "scoring_concentration",
    "usage_concentration", "weighted_ppa", "weighted_absence", "weighted_participation",
))

ADAPTED_FEATURE_NAMES = tuple(name for i, name in enumerate(FEATURE_NAMES)
                             if i not in {0, 4, 5, 6, 18, 19, 20})


@dataclass(frozen=True)
class TeamCounts:
    """One source offensive row. None means unverified; zero means observed.

    Possessions are this offense's source possessions, not a box-score estimate.
    FG makes/attempts include twos and threes. Source shot_attempts also includes
    shooting-foul attempts. Rebound chances are for this offense; defender_rebounds
    counts its *opponent's* defensive boards on these chances, not its own.
    """

    points: int | None
    possessions: int | None
    fg_made: int | None
    three_made: int | None
    fg_attempts: int | None
    turnovers: int | None
    shot_attempts: int | None
    offensive_rebounds: int | None
    rebound_chances: int | None
    defender_rebounds: int | None
    ft_attempts: int | None


@dataclass(frozen=True)
class PlayerCounts:
    """One rostered player's own totals, including recorded zero-second rows.

    shot_attempts and shot_attempt_points are source counts (including shooting
    fouls and their attributed points, not FGA or total player points). starter
    and missed are source flags, not inferred from minutes or injury status.
    Positive seconds override missed; zero seconds alone do not imply missed.
    """

    player: str
    seconds: float | None
    points: int | None
    shot_attempts: int | None
    shot_attempt_points: int | None
    turnovers: int | None
    starter: bool | None
    missed: bool | None


@dataclass(frozen=True)
class TeamGame:
    """One released team-game; opponent is the opposing offense in this game.

    players is the complete set of that team's recorded roster rows (including
    DNPs), or None if completeness is unknown. A player absent from a complete
    roster contributes no counts and is not a participation/absence observation.
    won is the historical result, never the target result.
    """

    game_id: str
    season: int
    team: str
    game_date: date
    offense: TeamCounts
    opponent: TeamCounts
    won: bool | None
    players: tuple[PlayerCounts, ...] | None


class _Unavailable(Exception):
    pass


_Count = TypeVar("_Count", bool, int, float)


def _observed(value: _Count | None) -> _Count:
    if value is None or not isfinite(value) or value < 0:
        raise _Unavailable
    return value


def _ratio(numerator: float, denominator: float) -> float:
    if denominator == 0:
        raise _Unavailable
    return numerator / denominator


def _pooled(rows: Iterable[TeamCounts], *fields: str) -> tuple[int, ...]:
    sums = [0] * len(fields)
    for row in rows:
        for i, field in enumerate(fields):
            sums[i] += _observed(getattr(row, field))
    return tuple(sums)


def _team(games: list[TeamGame], target: date, *, adapted: bool) -> tuple[float, ...]:
    offense = [g.offense for g in games]
    opponent = [g.opponent for g in games]
    fg, threes, fga, fta = _pooled(offense, "fg_made", "three_made", "fg_attempts", "ft_attempts")
    opp_fg, opp_threes, opp_fga = _pooled(opponent, "fg_made", "three_made", "fg_attempts")
    net = other = ()
    if not adapted:
        pts, poss, tov, shots, oreb, chances = _pooled(
            offense, "points", "possessions", "turnovers", "shot_attempts", "offensive_rebounds",
            "rebound_chances",
        )
        opp_pts, opp_poss, dreb, opp_chances = _pooled(
            opponent, "points", "possessions", "defender_rebounds", "rebound_chances",
        )
        net = (100 * _ratio(pts, poss) - 100 * _ratio(opp_pts, opp_poss),)
        other = (_ratio(tov, shots + tov), _ratio(oreb, chances), _ratio(dreb, opp_chances))
    gap = (target - games[-1].game_date).days
    return (
        *net, sum(_observed(g.won) for g in games) / len(games),
        _ratio(fg + .5 * threes, fga), _ratio(opp_fg + .5 * opp_threes, opp_fga),
        *other, _ratio(fta, fga), min(7, gap - 1), int(gap == 1),
        sum((target - g.game_date).days <= 7 for g in games),
    )


def _shares(counts: Counter[str]) -> dict[str, float]:
    total = max(sum(counts.values()), 1)
    return {player: count / total for player, count in counts.items()}


def _rotation(games: list[TeamGame], *, adapted: bool) -> tuple[float, ...]:
    rosters = []
    for game in games[-20:]:
        if not game.players:
            raise _Unavailable
        roster = {p.player: p for p in game.players}
        if len(roster) != len(game.players):
            raise ValueError("Duplicate player in team-game roster")
        rosters.append(roster)
    clocks = [Counter({p: _observed(row.seconds) for p, row in roster.items()})
              for roster in rosters]

    old, recent = Counter(), Counter()
    for i, clock in enumerate(clocks[-10:]):
        (old if i < 5 else recent).update(clock)
    top = sorted(_shares(old + recent).values(), reverse=True)
    recent_share = _shares(recent)
    continuity = sum(min(share, recent_share.get(p, 0)) for p, share in _shares(old).items())
    daily = [_shares(clock) for clock in clocks[-10:]]
    volatility = sum(sum(abs(a.get(p, 0) - b.get(p, 0))
                         for p in sorted(a.keys() | b.keys()))
                     for a, b in zip(daily, daily[1:])) / 18
    starters = [{p for p, row in roster.items() if _observed(row.starter)}
                for roster in rosters[-6:]]
    starter_continuity = sum(len(a & b) for a, b in zip(starters, starters[1:])) / 25
    points, usage = Counter(), Counter()
    for roster in rosters[-10:]:
        for p, row in roster.items():
            points[p] += _observed(row.points)
            if not adapted:
                usage[p] += _observed(row.shot_attempts) + _observed(row.turnovers)

    normal_minutes = Counter()
    for p in rosters[-1]:
        played = [clock[p] for clock in clocks if clock[p] > 0]
        normal_minutes[p] = sum(played) / max(len(played), 1) / 60
    weighted_ppa = ppa_weight = absence = participation = 0.0
    for p, weight in _shares(normal_minutes).items():
        records = [roster[p] for roster in rosters[-5:] if p in roster]
        if not adapted:
            attempts = sum(_observed(row.shot_attempts) for row in records)
            shot_points = sum(_observed(row.shot_attempt_points) for row in records)
            if attempts:
                weighted_ppa += weight * shot_points / attempts
                ppa_weight += weight
            absent = sum(_observed(row.seconds) == 0 and _observed(row.missed) for row in records)
            absence += weight * absent / len(records)
        played_count = sum(_observed(row.seconds) > 0 for row in records)
        participation += weight * played_count / len(records)

    other = () if adapted else (sum(share ** 2 for share in _shares(usage).values()),
                                 weighted_ppa / max(ppa_weight, 1e-12), absence)
    return (
        sum(top[:5]), sum(top[:7]),
        sum(seconds >= 600 for clock in clocks[-10:] for seconds in clock.values()) / 10,
        continuity, starter_continuity, volatility,
        sum(share ** 2 for share in _shares(points).values()),
        *other, participation,
    )


def build_features(
    history: Iterable[TeamGame], *, season: int, game_date: date, home_team: str, away_team: str,
) -> dict[str, float] | None:
    """Return the 22 differences in selection order, or None if not ready.

    Both teams need ten earlier dates in the target season. Season ratios use
    all prior games; rotation uses up to 20 for roles, ten for distribution,
    six for starter overlap and five for weighted form. Required unknowns and
    undefined team ratios are unavailable. Verified zero player totals retain
    upstream's zero-safe normalization. Duplicate keys/dates are invalid.
    """
    values = _differences(history, season, game_date, home_team, away_team, adapted=False)
    return None if values is None else dict(zip(FEATURE_NAMES, values, strict=True))


def build_adapted_features(
    history: Iterable[TeamGame], *, season: int, game_date: date, home_team: str, away_team: str,
) -> tuple[float, ...] | None:
    """Return only the retained differences in ADAPTED_FEATURE_NAMES order."""
    return _differences(history, season, game_date, home_team, away_team, adapted=True)


def _differences(history, season, game_date, home_team, away_team, *, adapted):
    if home_team == away_team:
        raise ValueError("Home and away teams must differ")
    by_team: dict[str, list[TeamGame]] = {home_team: [], away_team: []}
    for row in history:
        if row.season == season and row.game_date < game_date and row.team in by_team:
            by_team[row.team].append(row)
    for games in by_team.values():
        games.sort(key=lambda row: row.game_date)
        if len({row.game_date for row in games}) != len(games):
            raise ValueError("Cannot order two games for a team on the same date without tipoff times")
        if len({row.game_id for row in games}) != len(games):
            raise ValueError("Duplicate game ID for team")
    if any(len(games) < 10 for games in by_team.values()):
        return None
    try:
        home, away = (_team(games, game_date, adapted=adapted) + _rotation(games, adapted=adapted)
                      for games in by_team.values())
    except _Unavailable:
        return None
    return tuple(float(h - a) if adapted else h - a for h, a in zip(home, away, strict=True))
