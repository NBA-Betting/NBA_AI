"""Read-only adapter for the reduced regular-season Rouse profile."""

from collections import defaultdict
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from itertools import groupby
from math import isfinite
import re
import sqlite3

from .rouse_features import PlayerCounts, TeamCounts, TeamGame, build_adapted_features
from .temporal_pilot import EASTERN, Game

_REGULAR = 'Regular Season'
_LEAD = timedelta(hours=1)
_RELEASE = timedelta(hours=8)
_SHOOTING = ('pts', 'fga', 'fgm', 'fg3a', 'fg3m', 'fta', 'ftm')
_EVENTS = (*_SHOOTING, 'reb', 'ast', 'stl', 'blk', 'tov', 'pf', 'oreb', 'dreb', 'plus_minus')
_UNKNOWN = TeamCounts(None, None, None, None, None, None, None, None, None, None, None)


@dataclass(frozen=True)
class RouseRow:
    game: Game
    features: tuple[float, ...]


@dataclass(frozen=True)
class RouseFixture:
    game_id: str
    tip: datetime
    home: str
    away: str
    features: tuple[float, ...] | None


@dataclass(frozen=True)
class _Scheduled:
    game_id: str
    tip: datetime
    season: str
    home: str
    away: str
    status: int
    season_type: str
    box_finalized: bool

    @property
    def day(self) -> date:
        return self.tip.astimezone(EASTERN).date()


def _schedule(connection):
    games = []
    seen = set()
    for gid, stamp, home, away, status, season, season_type, box_finalized in connection.execute('''
        SELECT game_id, date_time_utc, home_team, away_team, status, season, season_type,
               boxscore_data_finalized FROM Games
    '''):
        tip = datetime.fromisoformat(stamp)
        if tip.utcoffset() is None:
            raise ValueError(f'Tipoff has no UTC offset: {gid}')
        if gid in seen:
            raise ValueError(f'Duplicate schedule game ID: {gid}')
        seen.add(gid)
        games.append(_Scheduled(gid, tip.astimezone(timezone.utc), season, home, away,
                                status, season_type, box_finalized == 1))
    return sorted(games, key=lambda g: (g.tip, g.game_id))


def _season_year(season):
    if (isinstance(season, str) and re.fullmatch(r'[0-9]{4}-[0-9]{4}', season)
            and int(season[:4]) + 1 == int(season[5:])):
        return int(season[:4])
    return None


def _released(game, day, cutoff):
    return game.day < day and game.tip < cutoff - _RELEASE


def _rows_by_game(connection, columns, table, ids, *, where=''):
    result = defaultdict(list)
    # Bound SQLite parameter counts without scanning target-game boxes in scoring.
    for start in range(0, len(ids), 500):
        batch = ids[start:start + 500]
        marks = ','.join('?' for _ in batch)
        for gid, *row in connection.execute(
            f'SELECT game_id, {columns} FROM {table} WHERE game_id IN ({marks}) {where}', batch,
        ):
            result[gid].append(tuple(row))
    return result


def _nonnegative_ints(values):
    return all(type(value) is int and value >= 0 for value in values)


def _shooting_valid(values):
    if not _nonnegative_ints(values):
        return False
    pts, fga, fgm, fg3a, fg3m, fta, ftm = values
    return (fg3m <= min(fg3a, fgm) and 0 <= fgm - fg3m <= fga - fg3a
            and ftm <= fta and pts == 2 * fgm + fg3m + ftm)


def _final(fixture, rows):
    if len(rows) != 1:
        return None, None
    home, away, period, hs, aws = rows[0]
    if ((home, away) != (fixture.home, fixture.away) or not _nonnegative_ints((hs, aws))
            or hs == aws or home == away
            or not all(isinstance(value, str) and value.strip() for value in (fixture.game_id, home, away))):
        return None, None
    return Game(fixture.game_id, fixture.tip, fixture.season, home, away, float(hs), float(aws)), period


def _team_boxes(rows, ids, final):
    if final is None or len(rows) != 2 or {row[0] for row in rows} != set(ids):
        return None
    boxes = {}
    for team, allowed, *shooting in rows:
        own, other = ((final.home_score, final.away_score) if team == ids[0]
                      else (final.away_score, final.home_score))
        if not _nonnegative_ints((allowed,)) or allowed != other or not _shooting_valid(shooting) or shooting[0] != own:
            return None
        boxes[team] = tuple(shooting)
    return boxes


def _rosters(rows, boxes, period):
    if type(period) is not int or period < 4 or any(row[0] not in boxes for row in rows):
        return {}
    if len({row[1] for row in rows}) != len(rows):
        return {}
    duration = (48 + (period - 4) * 5) * 60
    rosters = {}
    for team, totals in boxes.items():
        players = []
        sums = [0] * len(_SHOOTING)
        for tid, pid, position, minutes, *events in rows:
            if tid != team:
                continue
            if (type(pid) is not int or pid <= 0 or position not in ('', 'C', 'F', 'G')
                    or not _shooting_valid(events[:len(_SHOOTING)])
                    or not _nonnegative_ints(events[len(_SHOOTING):-1]) or type(events[-1]) is not int):
                break
            if minutes is None:  # Captured DNP, not a player inferred from absence.
                seconds = 0.0
            elif isinstance(minutes, (int, float)) and isfinite(minutes) and 0 <= minutes <= duration / 60:
                seconds = minutes * 60
            else:
                break
            if not seconds and (position or any(events)):
                break
            for i in range(len(sums)):
                sums[i] += events[i]
            players.append(PlayerCounts(str(pid), seconds, events[0], None, None, None, bool(position), None))
        else:
            # Source clocks are reported to seconds; allow at most half a second
            # of rounding per playing row in the team-minute reconciliation.
            played = sum(p.seconds > 0 for p in players)
            if (sum(p.starter for p in players) == 5 and tuple(sums) == totals
                    and abs(sum(p.seconds for p in players) - 5 * duration) <= played / 2 + 1e-8):
                rosters[team] = tuple(players)
    return rosters


def _counts(shooting):
    pts, fga, fgm, _, fg3m, fta, _ = shooting
    return TeamCounts(pts, None, fgm, fg3m, fga, None, None, None, None, None, fta)


class _History:
    def __init__(self, connection, historical, targets=()):
        historical = list(historical)
        ids = [g.game_id for g in historical if g.box_finalized]
        finals = _rows_by_game(connection, 'home, away, period, home_score, away_score', 'GameStates',
                               list(dict.fromkeys([g.game_id for g in historical] + [g.game_id for g in targets])),
                               where='AND is_final_state = 1')
        team_rows = _rows_by_game(connection, 'team_id, pts_allowed, ' + ', '.join(_SHOOTING), 'TeamBox', ids)
        player_rows = _rows_by_game(connection, 'team_id, player_id, position, min, ' + ', '.join(_EVENTS),
                                    'PlayerBox', ids)
        teams = defaultdict(list)
        for tid, abbreviation in connection.execute('SELECT team_id, abbreviation FROM Teams'):
            teams[abbreviation].append(tid)
        self.labels = {g.game_id: _final(g, finals[g.game_id])[0] for g in targets}
        self.sides = defaultdict(list)
        for g in historical:
            final, period = _final(g, finals[g.game_id])
            home_ids, away_ids = teams[g.home], teams[g.away]
            team_ids = (*home_ids, *away_ids)
            valid_teams = (len(home_ids) == len(away_ids) == 1 and home_ids != away_ids
                           and all(isinstance(tid, str) and tid.strip() for tid in team_ids))
            boxes = _team_boxes(team_rows[g.game_id], team_ids, final) if g.box_finalized and valid_teams else None
            rosters = _rosters(player_rows[g.game_id], boxes, period) if boxes else {}
            h, a = (_counts(boxes[ids[0]]) for ids in (home_ids, away_ids)) if boxes else (_UNKNOWN, _UNKNOWN)
            for team, team_ids, offense, opponent, home in (
                (g.home, home_ids, h, a, True), (g.away, away_ids, a, h, False),
            ):
                row = TeamGame(g.game_id, _season_year(g.season), team, g.day, offense, opponent,
                               bool(final.home_win) == home if final else None,
                               rosters.get(team_ids[0]) if len(team_ids) == 1 else None)
                self.sides[g.season, team].append((g, row))

    def features(self, game, cutoff):
        year = _season_year(game.season)
        if (year is None or game.season_type != _REGULAR or game.home == game.away
                or not all(isinstance(value, str) and value.strip() for value in (game.home, game.away))):
            return None
        day = game.day
        history = [row for team in (game.home, game.away) for source, row in self.sides[game.season, team]
                   if _released(source, day, cutoff)]
        if len({(row.team, row.game_date) for row in history}) != len(history):
            return None
        return build_adapted_features(history, season=year, game_date=day, home_team=game.home, away_team=game.away)


def _is_final(game):
    return game.status == 3 and game.season_type == _REGULAR


def load_training_rows(connection: sqlite3.Connection, seasons: tuple[str, str]) -> list[RouseRow]:
    """Load ordered, scoreable regular-season finals for the supplied seasons."""
    schedule = _schedule(connection)
    targets = [game for game in schedule if _is_final(game) and game.season in seasons]
    if not targets:
        return []
    slates = {day: next(games).tip - _LEAD for day, games in groupby(schedule, key=lambda g: g.day)}
    last_day = targets[-1].day
    history = _History(connection, (game for game in targets if _released(game, last_day, slates[last_day])), targets)
    rows = []
    for game in targets:
        label = history.labels[game.game_id]
        if label is not None and (features := history.features(game, slates[game.day])) is not None:
            rows.append(RouseRow(label, features))
    return rows


def score_features_for_day(connection: sqlite3.Connection, *, day: date) -> tuple[datetime, list[RouseFixture]]:
    """Return a shared UTC cutoff and scheduled fixtures (None when unscoreable).

    An Eastern date with no slate has no cutoff and raises ValueError.
    """
    schedule = _schedule(connection)
    slate = [game for game in schedule if game.day == day]
    if not slate:
        raise ValueError(f'No games on Eastern slate {day}')
    cutoff = slate[0].tip - _LEAD
    fixtures = [game for game in slate if game.status == 1]
    seasons = {game.season for game in fixtures if game.season_type == _REGULAR}
    history = _History(connection, (game for game in schedule if _is_final(game) and game.season in seasons
                                    and _released(game, day, cutoff)))
    return cutoff, [RouseFixture(g.game_id, g.tip, g.home, g.away, history.features(g, cutoff)) for g in fixtures]
