"""Offline descriptive rotation inputs and observation-only injury coverage.

Player boxes come from the stored snapshot; replay release is a timing proxy,
not proof of when box scores were finalized or available. Observed minutes do
not verify an as-of roster, availability, replacement impact, usage rate or BPM.
"""

from collections import defaultdict
from datetime import datetime, timezone
from math import isfinite


ROTATION_NAMES = (
    'top8_minutes_share', 'top8_points_per36', 'top8_rebounds_per36',
    'top8_assists_per36', 'top8_turnovers_per36', 'top8_efg',
)


def load_player_boxes(connection, seasons):
    """Index valid PlayerBox observations by (game ID, team abbreviation).

    Ignore unmapped/nonparticipant teams and zero/blank-minute rows with no
    recorded production (e.g. DNPs). Invalidate a team-game on malformed
    playing rows rather than silently removing players from its minute share.
    This validates observed rows, not whether the snapshot has every player.
    """
    seasons = tuple(seasons)
    if not seasons:
        return {}
    placeholders = ', '.join('?' for _ in seasons)
    rows = connection.execute(f'''
        WITH valid_teams AS (
            SELECT team_id, abbreviation FROM Teams
            WHERE abbreviation IS NOT NULL AND trim(abbreviation) <> ''
            GROUP BY team_id HAVING count(*) = 1
        )
        SELECT g.game_id, t.abbreviation, p.player_id, p.min,
               p.pts, p.reb, p.ast, p.tov, p.fga, p.fgm, p.fg3m
        FROM PlayerBox p JOIN valid_teams t ON t.team_id = p.team_id
        JOIN Games g ON g.game_id = p.game_id
        WHERE g.season IN ({placeholders}) AND t.abbreviation IN (g.home_team, g.away_team)
        ORDER BY g.game_id, t.abbreviation, p.player_id
    ''', seasons)
    boxes = defaultdict(dict)
    invalid = set()
    for game_id, team, player, minutes, *stats in rows:
        key = game_id, team
        if (minutes is None or minutes == 0) and all(s is None or s == 0 for s in stats):
            continue
        if (not isinstance(player, int) or player <= 0 or player in boxes[key]
                or not all(isinstance(v, (float, int)) and isfinite(v) and v >= 0
                           for v in (minutes, *stats))
                or not minutes or not stats[6] <= stats[5] <= stats[4]):
            invalid.add(key)
            continue
        boxes[key][player] = (minutes, *stats)
    return {key: box for key, box in boxes.items() if box and key not in invalid}


def rotation_vector(history, team, player_boxes):
    """Summarize the top eight (or fewer) by minutes, player ID breaking ties.

    Use up to 10 latest released games for the team (minimum five); return
    None for any gap in that window, without replacing it with an older box.
    Minutes share uses total observed team minutes, counting players only on
    the team of interest; per-36 rates and eFG pool selected players' counts
    over all their appearances. No selected field goal attempts means no vector.
    """
    window = history[-10:]
    if len(window) < 5:
        return None
    totals = defaultdict(lambda: [0.0] * 8)
    for game in window:
        box = player_boxes.get((game.game_id, team))
        if not box:
            return None
        for player, row in box.items():
            for i, value in enumerate(row):
                totals[player][i] += value
    top = sorted(totals, key=lambda p: (-totals[p][0], p))[:8]
    minutes, pts, reb, ast, tov, fga, fgm, fg3m = map(sum, zip(*(totals[p] for p in top)))
    if not fga:
        return None
    team_minutes = sum(row[0] for row in totals.values())
    vector = (minutes / team_minutes, *(v / minutes * 36 for v in (pts, reb, ast, tov)),
              (fgm + .5 * fg3m) / fga)
    return vector if all(isfinite(v) for v in vector) else None


def _utc_stamp(value):
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.utcoffset() is not None:
            return stamp.astimezone(timezone.utc)
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def injury_coverage(connection, games, cutoffs):
    """Count latest eligible official submissions per team on each game's Eastern date.

    An eligible submission has aware publication and fetch times, in order,
    both at or before the supplied game cutoff. An eligible empty submission
    still counts; missing coverage is not evidence that anyone was available.
    Quality counts refer to the selected submissions per game/team, not to
    unique players or inferred rosters. Counts are None when the source tables
    needed to compute them are absent. Never consult latest-only injury data.
    """
    tables = {name for (name,) in connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' "
        "AND name IN ('InjuryReportSubmissions', 'InjuryReportHistory')"
    )}
    submissions_available = 'InjuryReportSubmissions' in tables
    history_available = 'InjuryReportHistory' in tables
    quality_available = submissions_available and history_available

    submissions = defaultdict(list)
    if submissions_available:
        for day, team, raw, fetched in connection.execute('''
            SELECT game_date, team, report_time_utc, fetched_at FROM InjuryReportSubmissions
        '''):
            published, observed = _utc_stamp(raw), _utc_stamp(fetched)
            if published is not None and observed is not None and published <= observed:
                submissions[day, team].append((published, observed, raw))
        for reports in submissions.values():
            reports.sort(reverse=True)

    quality = {}
    if quality_available:
        quality = {(day, team, raw): (count, unresolved)
                   for day, team, raw, count, unresolved in connection.execute('''
            SELECT game_date, team, report_time_utc, count(*),
                   sum(CASE WHEN nba_player_id IS NULL OR nba_player_id <= 0 THEN 1 ELSE 0 END)
            FROM InjuryReportHistory GROUP BY game_date, team, report_time_utc
        ''')}

    by_season = {}
    for game in games:
        cutoff = cutoffs.get(game.game_id)
        if not isinstance(cutoff, datetime) or cutoff.utcoffset() is None:
            raise ValueError(f'timezone-aware cutoff required for {game.game_id}')
        cutoff = cutoff.astimezone(timezone.utc)
        counts = by_season.setdefault(game.season, {
            'total_games': 0, 'both_teams': 0, 'one_team': 0, 'neither_team': 0,
            'selected_history_rows': 0 if quality_available else None,
            'unresolved_ids': 0 if quality_available else None,
        })
        day = game.day.isoformat()
        covered = 0
        for team in (game.home, game.away):
            for published, observed, raw in submissions.get((day, team), ()):
                if published > cutoff or observed > cutoff:
                    continue
                covered += 1
                if quality_available:
                    rows, unresolved = quality.get((day, team, raw), (0, 0))
                    counts['selected_history_rows'] += rows
                    counts['unresolved_ids'] += unresolved
                break
        counts['total_games'] += 1
        counts[('neither_team', 'one_team', 'both_teams')[covered]] += 1

    return {'submissions_available': submissions_available, 'history_available': history_available,
            'as_of_roster_verified': False, 'injuries_modeled': False,
            'by_season': dict(sorted(by_season.items()))}
