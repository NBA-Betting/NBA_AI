"""Preregister, capture and settle an offline NBA prospective comparison."""

import argparse
from datetime import date, datetime, time, timedelta, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
import sys
import sqlite3
from urllib.parse import urlsplit

import numpy as np

from src.predictions import prospective_candidate as candidate
from src.predictions.temporal_pilot import EASTERN, _losses, _metrics, paired_log_loss

PLAN = 'nba-prospective-plan-v1'
RECEIPT = 'nba-prospective-receipt-v1'
REPORT = 'nba-prospective-report-v1'
UTC = timezone.utc


def _now():
    return datetime.now(UTC)


def _instant(value, *, naive_utc=False):
    stamp = datetime.fromisoformat(value)
    if stamp.tzinfo is None:
        if not naive_utc:
            raise ValueError('expected timezone-aware timestamp')
        if len(value) < 16 or value[10] not in (' ', 'T'):
            raise ValueError('expected explicit API date and time')
        stamp = stamp.replace(tzinfo=UTC)
    return stamp.astimezone(UTC)


def _day(value):
    day = date.fromisoformat(value)
    if value != day.isoformat():
        raise ValueError('expected Eastern date in YYYY-MM-DD format')
    return day


def _midnight(day):
    return datetime.combine(day, time.min, EASTERN).astimezone(UTC)


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError('duplicate JSON field')
    return result


def _json(path):
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=_unique), sha256(raw).hexdigest()


def _digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def _snapshot_digest(path):
    if any(path.with_name(path.name + s).exists() for s in ('-wal', '-shm', '-journal')):
        raise ValueError('snapshot must be standalone without SQLite sidecars')
    with path.open('rb') as stream:
        header = stream.read(20)
        if not header.startswith(b'SQLite format 3\0') or header[18:20] != b'\x01\x01':
            raise ValueError('snapshot must be a standalone rollback-mode SQLite copy')
        stream.seek(0)
        return file_digest(stream, 'sha256').hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _origin(value):
    parsed = urlsplit(value)
    _require(value.isascii() and all(ord(c) > 32 and ord(c) != 127 for c in value)
             and parsed.scheme == 'https' and parsed.hostname and parsed.username is None
             and parsed.password is None and not any(c in value for c in '\\%')
             and value == f'https://{parsed.netloc}' and parsed.port != 0,
             'expected credential-free HTTPS deployment origin')
    return value


def _preregister(args):
    start, end = args.start, args.end
    _require(start <= end, 'window end precedes start')
    verification, verification_hash = _json(args.verification)
    _origin(verification['origin'])
    _require(all(candidate._identity(verification[k]) for k in ('deployment_id', 'default_model')),
             'deployment verification must identify the release and default model')
    proof = args.proof.read_bytes()
    _require(bool(proof.strip()), 'deployment verification evidence is empty')
    model_hash = _digest(args.model)
    model = candidate.load_model(args.model)
    _require(model_hash == _digest(args.model), 'frozen model changed while validating it')
    now = _now()
    _require(now < _midnight(start), 'preregistration must be before the window')
    _require(model.last_tip < now and _instant(verification['verified_at_utc']) <= now,
             'model training and deployment verification must precede preregistration')
    candidate._seal(args.plan, {
        'schema': PLAN, 'created_at_utc': now.isoformat(), 'start_et': start.isoformat(), 'end_et': end.isoformat(),
        'deployment': {k: verification[k] for k in ('origin', 'deployment_id', 'default_model', 'verified_at_utc')},
        'sha256': {'model': model_hash, 'verification': verification_hash, 'proof': sha256(proof).hexdigest()},
    })


def _plan(path):
    plan, digest = _json(path)
    start, end = _day(plan['start_et']), _day(plan['end_et'])
    created = _instant(plan['created_at_utc'])
    _require(plan['schema'] == PLAN and start <= end and
             _instant(plan['deployment']['verified_at_utc']) <= created < _midnight(start), 'invalid preregistration')
    return plan, digest, start, end, created


def _receipt_path(plan, day):
    return plan.with_name(f'{day.isoformat()}.receipt.json')


def _probability(value, label):
    _require(value is None or (candidate._number(value) and 0 <= value <= 1), f'invalid probability: {label}')
    return value


def _fixture(row, *, api=False):
    if api:
        return row['home_team'], row['away_team'], _instant(row['date_time_utc'], naive_utc=True)
    return row['home'], row['away'], _instant(row['tip_utc'])


def _api_forecast(body, target, received):
    gid = target['game_id']
    if gid not in body:
        return None, None, 'game_absent'
    game = body[gid]
    _require(_fixture(game, api=True) == _fixture(target) and game['season'] == candidate.EVALUATION
             and game['season_type'] == 'Regular Season', f'API fixture drift: {gid}')
    _require(type(game['status']) is int and game['status'] == 1, f'API fixture is not scheduled: {gid}')
    pre = game['predictions']['pre_game']
    if pre == {}:
        return None, None, 'forecast_absent'
    prob = _probability(pre['prediction_set'].get('pred_home_win_pct'), f'{gid} API')
    stamp = _instant(pre['prediction_datetime'], naive_utc=True)
    _require(stamp <= received, f'API prediction is later than HTTP receipt: {gid}')
    return prob, stamp.isoformat(), 'probability_absent' if prob is None else None


def _capture(args):
    plan, plan_hash, start, end, created = _plan(args.plan)
    day = args.date
    _require(start <= day <= end, 'capture date is outside the registered window')
    deployment = plan['deployment']
    attestation, attestation_hash = _json(args.attestation)
    url = f"{_origin(deployment['origin'])}/api/games?date={day.isoformat()}"
    _require(attestation['url'] == url, 'expected the registered HTTPS /api/games?date= URL without overrides')
    _require(attestation['deployment_id'] == deployment['deployment_id']
             and type(attestation['http_status']) is int and attestation['http_status'] == 200,
             'unregistered deployment or unsuccessful HTTP response')
    received = _instant(attestation['http_received_at_utc'])
    snapshot_at = _instant(attestation['snapshot_at_utc'])
    body, response_hash = _json(args.response)
    _require(isinstance(body, dict) and 'error' not in body, 'expected a successful Games API object keyed by game ID')

    frozen_hash = plan['sha256']['model']
    _require(_digest(args.model) == frozen_hash, 'frozen model does not match preregistration')
    snapshot_hash = _snapshot_digest(args.snapshot)
    # Consume T1's score schema directly from its producer, not an unbound external score file.
    score = candidate.score_snapshot(args.snapshot, candidate.load_model(args.model), day)
    _require(_snapshot_digest(args.snapshot) == snapshot_hash and _digest(args.model) == frozen_hash,
             'snapshot or frozen model changed while scoring')
    cutoff = _instant(score['cutoff_utc'])
    earliest = min(_instant(row['tip_utc']) for row in score['targets'])
    targets = []
    for row in score['targets']:
        _probability(row['p_home'], f"{row['game_id']} candidate")
        api_p, stamp, reason = _api_forecast(body, row, received)
        targets.append(dict(row, api_p_home=api_p, api_prediction_at_utc=stamp, api_missing=reason))
    score_hash = sha256(json.dumps(score, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
    now = _now()
    _require(now < earliest, 'receipt must be sealed before earliest tip')
    _require(created <= min(snapshot_at, received) and max(snapshot_at, received) <= min(now, cutoff),
             'inputs must be observed after preregistration and by the cutoff and seal')
    candidate._seal(_receipt_path(args.plan, day), {
        'schema': RECEIPT, 'provenance': 'operator_attested_offline_capture',
        'candidate_schema': score['schema'], 'candidate_provenance': score['provenance'],
        'date_et': score['date_et'], 'cutoff_utc': cutoff.isoformat(), 'sealed_at_utc': now.isoformat(),
        'url': url, 'deployment': deployment, 'snapshot_at_utc': snapshot_at.isoformat(),
        'http_received_at_utc': received.isoformat(), 'targets': targets,
        'sha256': {'plan': plan_hash, 'model': frozen_hash, 'snapshot': snapshot_hash, 'response': response_hash,
                   'attestation': attestation_hash, 'candidate_score': score_hash},
    })


def _settle(args):
    plan, plan_hash, day, end, created = _plan(args.plan)
    _require(_now().astimezone(EASTERN).date() > end, 'settlement must be after the registered window')
    rows, receipt_hashes, missing_days = {}, {}, []
    while day <= end:
        key = day.isoformat()
        path = _receipt_path(args.plan, day)
        if path.exists():
            receipt, receipt_hashes[key] = _json(path)
            _require(receipt['schema'] == RECEIPT and receipt['date_et'] == key and
                     receipt['sha256']['plan'] == plan_hash and receipt['sha256']['model'] == plan['sha256']['model'] and
                     receipt['deployment'] == plan['deployment'], f'receipt does not match plan: {key}')
            cutoff = _instant(receipt['cutoff_utc'])
            sealed = _instant(receipt['sealed_at_utc'])
            observed = [_instant(receipt[k]) for k in ('snapshot_at_utc', 'http_received_at_utc')]
            earliest = min(_instant(row['tip_utc']) for row in receipt['targets'])
            _require(cutoff == earliest - timedelta(hours=1) and sealed < earliest and
                     created <= min(observed) <= max(observed) <= min(cutoff, sealed), f'invalid receipt chronology: {key}')
            for row in receipt['targets']:
                gid = row['game_id']
                _require(gid not in rows and _instant(row['tip_utc']).astimezone(EASTERN).date() == day,
                         f'duplicate or wrong-date captured fixture: {gid}')
                for field in ('p_home', 'api_p_home'):
                    _probability(row[field], f'{gid} {field}')
                rows[gid] = dict(row, date_et=key, home_win=None)
        else:
            missing_days.append(key)
        if day == end:
            break
        day += timedelta(days=1)

    finals, finals_hash = _json(args.finals)
    _require(isinstance(finals, list), 'expected a list of explicit finals')
    for final in finals:
        gid = final['game_id']
        _require(gid in rows and rows[gid]['home_win'] is None, f'unknown or duplicate final: {gid}')
        _require(_fixture(final) == _fixture(rows[gid]), f'final fixture drift: {gid}')
        home, away = final['home_score'], final['away_score']
        _require(final['status'] == 'final' and all(type(n) is int and n >= 0 for n in (home, away)) and home != away,
                 f'expected an explicit untied final: {gid}')
        rows[gid]['home_win'] = int(home > away)

    missing_candidate = [gid for gid, row in rows.items() if row['p_home'] is None]
    missing_api = [gid for gid, row in rows.items() if row['api_p_home'] is None]
    unresolved = [gid for gid, row in rows.items() if row['home_win'] is None]
    matched = [row for row in rows.values() if row['p_home'] is not None and row['api_p_home'] is not None]
    paired = [row for row in matched if row['home_win'] is not None]
    metrics, intervals = None, None
    if paired:
        y = np.array([row['home_win'] for row in paired])
        predictions = {name: np.array([row[field] for row in paired], dtype=float)
                       for name, field in (('candidate', 'p_home'), ('api', 'api_p_home'))}
        losses = {name: _losses(p, y) for name, p in predictions.items()}
        metrics = {name: _metrics(p, y, losses[name]) for name, p in predictions.items()}
        intervals = paired_log_loss([_day(row['date_et']) for row in paired], losses,
                                    {'candidate_minus_api': ('candidate', 'api')})
    candidate._seal(args.out, {
        'schema': REPORT, 'start_et': plan['start_et'], 'end_et': plan['end_et'], 'deployment': plan['deployment'],
        'sha256': {'plan': plan_hash, 'finals': finals_hash, 'receipts_by_date_et': receipt_hashes},
        'coverage': {'targets': len(rows), 'missing_candidate': len(missing_candidate), 'missing_api': len(missing_api),
                     'unresolved': len(unresolved), 'matched_forecasts': len(matched), 'paired_finals': len(paired)},
        'missing_receipt_dates_et': missing_days, 'missing_candidate_game_ids': missing_candidate,
        'missing_api_game_ids': missing_api, 'unresolved_game_ids': unresolved,
        'paired_metrics': metrics, 'paired_log_loss': intervals, 'targets': list(rows.values()),
    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    definitions = [
        ('preregister', _preregister, 'seal a new plan before its first Eastern date',
         {'model': 'T1 frozen model', 'verification': 'deployment verification JSON', 'proof': 'deployment evidence file'},
         {'start': 'first Eastern date (inclusive)', 'end': 'last Eastern date (inclusive)'}),
        ('capture', _capture, 'seal one cutoff-aligned slate before its earliest tip',
         {'model': 'registered T1 frozen model', 'snapshot': 'standalone disposable scheduled SQLite snapshot',
          'response': 'raw Games API JSON response', 'attestation': 'operator HTTP and snapshot observations JSON'},
         {'date': 'target Eastern date within the plan'}),
        ('settle', _settle, 'report paired metrics after the Eastern window without modifying evidence',
         {'finals': 'explicit finals JSON list', 'out': 'new report JSON file; never overwritten'}, {}),
    ]
    for name, handler, help_text, paths, dates in definitions:
        command = commands.add_parser(name, help=help_text, description=help_text)
        command.set_defaults(handler=handler)
        command.add_argument('--plan', type=Path, required=True, help='plan JSON in a dedicated comparison directory')
        for option, description in paths.items():
            command.add_argument('--' + option, type=Path, required=True, help=description)
        for option, description in dates.items():
            command.add_argument('--' + option, type=_day, required=True, help=description + ' (YYYY-MM-DD)')
    args = parser.parse_args(argv)
    try:
        args.handler(args)
    except (OSError, sqlite3.Error, ValueError, KeyError, TypeError, AttributeError, OverflowError) as error:
        print(f'Prospective comparison: {str(error).rstrip(".")}.', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
