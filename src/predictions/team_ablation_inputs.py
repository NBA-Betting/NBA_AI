"""Historical team features for the frozen ablation study."""

from collections import Counter, defaultdict
from math import isfinite
from statistics import fmean

METRIC_NAMES = (
    'ortg', 'drtg', 'net_rating', 'pace', 'efg', 'ts', 'tov_pct',
    'orb_pct', 'drb_pct', 'ftr', 'opp_efg',
)
WINDOWS = ('season', 'l5', 'l10', 'ewma')


def _nonnegative(value):
    number = float(value)
    if not isfinite(number) or number < 0:
        raise ValueError('invalid box number')
    return number


def _counts(values):
    numbers = tuple(map(_nonnegative, values))
    if not all(number.is_integer() for number in numbers):
        raise ValueError('fractional count')
    return numbers


def _player_rebounds(rows, teams, duration):
    rebounds = {team: [] for team in teams}
    time_on_floor = dict.fromkeys(teams, 0.0)
    seen = set()
    for team, player, minutes, offensive, defensive, *events in rows:
        if team not in rebounds or player is None or player in seen:
            raise ValueError('unexpected or duplicate player row')
        seen.add(player)
        if minutes is None and not any(_counts((offensive, defensive, *events))):
            continue  # The stored did-not-play convention is NULL minutes and zero events.
        played = _nonnegative(minutes)
        if played > duration + .1:
            raise ValueError('player minutes exceed game duration')
        if played > 0:
            rebounds[team].append(_counts((offensive, defensive)))
            time_on_floor[team] += played
    if (not all(rebounds.values()) or
            any(abs(total - 5 * duration) > 1 for total in time_on_floor.values())):
        raise ValueError('incomplete positive-minute player rows')
    return {team: tuple(map(sum, zip(*rows))) for team, rows in rebounds.items()}


def _box(values, points, off_reb):
    pts, fga, fgm, threes, fta, ftm, tov = _counts(values)
    if (pts != points or pts != 2 * fgm + threes + ftm
            or not 0 <= threes <= fgm <= fga or fga == 0
            or ftm > fta or off_reb > fga - fgm + fta - ftm):
        raise ValueError('inconsistent team box')
    plays = fga + .44 * fta + tov
    possession_estimate = plays - off_reb
    if possession_estimate <= 0:
        raise ValueError('invalid possession estimate')
    return pts, possession_estimate, (fgm + .5 * threes) / fga, pts / (2 * (fga + .44 * fta)), tov / plays, fta / fga


def _pair(home, away, rebounds, duration):
    poss = fmean((home[1], away[1]))
    pace = poss * 48 / duration
    vectors = []
    for (pts, _, efg, ts, tov, ftr), opponent, (orb, drb), (opp_orb, opp_drb) in (
        (home, away, *rebounds), (away, home, *reversed(rebounds)),
    ):
        ortg, drtg = 100 * pts / poss, 100 * opponent[0] / poss
        vectors.append((ortg, drtg, ortg - drtg, pace, efg, ts, tov,
                        orb / (orb + opp_drb), drb / (drb + opp_orb), ftr, opponent[2]))
    if not all(isfinite(value) for vector in vectors for value in vector):
        raise ValueError('non-finite metric')
    return vectors


def load_team_metrics(connection, seasons):
    """Return paired vectors indexed by (game ID, team abbreviation).

    Both sides must match Games, a unique final GameStates row, and the Teams
    mapping. Either both vectors are emitted or neither is (so missing pairs
    can be counted against the caller's game cohort).

    Shared estimated possessions are the mean of each side's
    FGA + .44*FTA - ORB + TOV. ORtg and DRtg are points scored and allowed
    per 100 shared possessions, and net rating is their difference. Pace
    scales those same possessions to 48 minutes using the final period:
    48 regulation minutes plus five for each overtime. Unknown/invalid final
    periods are rejected, not assumed to be regulation.

    Shooting and rebounding rates are fractions. eFG = (FGM + .5*3PM)/FGA,
    TS = PTS/[2*(FGA + .44*FTA)], TOV% = TOV/(FGA + .44*FTA + TOV),
    and FTr = FTA/FGA. Opponent eFG is the other side's eFG. ORB% and DRB%
    are ORB/(ORB + opponent DRB) and DRB/(DRB + opponent ORB), using only
    player-credited rebounds (positive-minute PlayerBox sums, also used in
    the possession estimate). NULL minutes with explicitly zero events mark
    a non-participant only; each side's reported minutes must reconcile to
    five times game duration within one minute for rounding. These are box-score estimates, not play-by-play
    possessions or official rates; uncredited team rebounds are excluded.
    """
    seasons = tuple(seasons)
    if not seasons:
        return {}
    placeholders = ', '.join('?' for _ in seasons)
    scoped = f'''
        WITH cohort AS (
            SELECT game_id, home_team, away_team FROM Games
            WHERE season IN ({placeholders}) AND status = 3 AND season_type = 'Regular Season'
        )
    '''
    games = list(connection.execute(scoped + 'SELECT * FROM cohort', seasons))
    counts = Counter(gid for gid, _, _ in games)

    def grouped(table, columns, condition=''):
        rows = defaultdict(list)
        for gid, *values in connection.execute(scoped + f'''
            SELECT b.game_id, {columns} FROM {table} b
            WHERE b.game_id IN (SELECT game_id FROM cohort) {condition}
        ''', seasons):
            rows[gid].append(values)
        return rows

    finals = grouped('GameStates', 'period, home_score, away_score', 'AND is_final_state = 1')
    boxes = grouped('TeamBox', 'team_id, pts, fga, fgm, fg3m, fta, ftm, tov')
    players = grouped('PlayerBox', 'CAST(team_id AS TEXT), CAST(player_id AS TEXT), min, oreb, dreb, '
                      'pts, fga, fta, tov, ast, stl, blk, pf')
    mappings = [(str(team_id), abbr) for team_id, abbr in connection.execute(
        'SELECT team_id, abbreviation FROM Teams') if team_id is not None]
    id_counts = Counter(team_id for team_id, _ in mappings)
    abbr_counts = Counter(abbr for _, abbr in mappings)
    team_ids = {abbr: team_id for team_id, abbr in mappings
                if abbr and id_counts[team_id] == abbr_counts[abbr] == 1}

    metrics = {}
    for gid, home, away in games:
        if not gid or counts[gid] != 1 or home == away or len(finals[gid]) != 1 or len(boxes[gid]) != 2:
            continue
        if home not in team_ids or away not in team_ids:
            continue
        pair_ids = (team_ids[home], team_ids[away])
        by_team = {str(team_id): values for team_id, *values in boxes[gid] if team_id is not None}
        if set(by_team) != set(pair_ids):
            continue
        try:
            period, hs, aws = _counts(finals[gid][0])
            if period < 4 or hs == aws:
                continue
            duration = 48 + 5 * (period - 4)
            by_player = _player_rebounds(players[gid], pair_ids, duration)
            rebounds = tuple(by_player[team_id] for team_id in pair_ids)
            home_box, away_box = (_box(by_team[team], score, orb)
                                  for team, score, (orb, _) in zip(pair_ids, (hs, aws), rebounds))
            pair = _pair(home_box, away_box, rebounds, duration)
        except (TypeError, ValueError, OverflowError, ZeroDivisionError):
            continue
        metrics[gid, home], metrics[gid, away] = pair
    return metrics


def team_windows(history, team, season, metrics):
    """Summarize an ascending, already-released history for one team.

    Skip missing pairs and require at least five valid target-season games
    for every window. L5 and L10 average the latest five or up to ten valid
    released games, respectively (L10 may span seasons during warm-up).
    Season and EWMA reset each season; EWMA starts at the first valid vector
    and updates as .25*current + .75*previous. A caller can subtract paired
    vectors to build home-minus-away features without losing either side.
    """
    valid = [(game.season, metrics[game.game_id, team]) for game in history
             if (game.game_id, team) in metrics]
    current = [vector for played_season, vector in valid if played_season == season]
    if len(current) < 5:
        return None
    recent = [vector for _, vector in valid[-10:]]
    ewma = current[0]
    for vector in current[1:]:
        ewma = tuple(.25 * value + .75 * previous for value, previous in zip(vector, ewma))

    def mean(vectors):
        return tuple(map(fmean, zip(*vectors)))

    return dict(zip(WINDOWS, (mean(current), mean(recent[-5:]), mean(recent), ewma)))
