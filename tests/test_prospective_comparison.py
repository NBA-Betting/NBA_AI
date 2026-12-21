from datetime import date, datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
from contextlib import closing

import pytest

from src.predictions import prospective_candidate as candidate
from tests.test_prospective_candidate import add_slate
from tests.test_team_player_mvp import snapshot


def test_offline_comparison_workflow(monkeypatch, capsys):
    from src.predictions import prospective_comparison as comparison

    with TemporaryDirectory() as directory:
        root = Path(directory)
        model, db, plan = (root / name for name in ('model.json', 'slate.sqlite', 'plan.json'))
        snapshot(db)
        add_slate(db)
        with closing(sqlite3.connect(db)) as conn, conn:
            conn.execute("UPDATE Games SET date_time_utc = '2026-11-06T04:00:00Z' WHERE game_id = '2026-4'")
        before = db.read_bytes()
        assert candidate.main(['freeze', '--db', str(db), '--out', str(model)]) == 0
        assert capsys.readouterr() == ('', '')

        def clock(value):
            monkeypatch.setattr(comparison, '_now', lambda: datetime.fromisoformat(value).replace(tzinfo=timezone.utc))

        def write(name, data):
            path = root / name
            path.write_text(json.dumps(data), encoding='utf-8')
            return path

        def read(path):
            return json.loads(path.read_bytes())

        def digest(path):
            return sha256(path.read_bytes()).hexdigest()

        def run(command, error=None, **options):
            argv = [command, '--plan', str(plan)]
            for key, value in options.items():
                argv.extend(['--' + key.replace('_', '-'), str(value)])
            assert comparison.main(argv) == (2 if error else 0)
            assert capsys.readouterr() == ('', f'Prospective comparison: {error}.\n' if error else '')

        verification = write('verification.json', {
            'origin': 'https://nba.example', 'deployment_id': 'test-release', 'default_model': 'synthetic-tree',
            'verified_at_utc': '2026-11-04T22:00:00Z',
        })
        proof = write('proof.json', {'synthetic': 'not deployed evidence'})
        preregister = dict(start='2026-11-06', end='2026-11-07', model=model,
                           verification=verification, proof=proof)
        clock('2026-11-06T04:00:00')  # Still November 5 in New York.
        run('preregister', **preregister)
        registered = plan.read_bytes()
        assert read(plan)['sha256'] == {'model': digest(model), 'verification': digest(verification), 'proof': digest(proof)}
        run('preregister', 'output already exists', **preregister)
        assert plan.read_bytes() == registered
        clock('2026-11-06T05:00:00')
        run('preregister', 'preregistration must be before the window', **preregister)

        url = 'https://nba.example/api/games?date=2026-11-06'
        attest = {'url': url, 'http_status': 200, 'http_received_at_utc': '2026-11-06T12:00:00Z',
                  'snapshot_at_utc': '2026-11-06T11:59:00Z', 'deployment_id': 'test-release'}
        attestation = write('attestation.json', attest)
        prediction = {'prediction_datetime': '2026-11-06 11:59:00',
                      'prediction_set': {'pred_home_win_pct': .25}}
        fixture = {'date_time_utc': '2026-11-07 00:00:00', 'home_team': 'A', 'away_team': 'B',
                   'status': 1, 'season': '2026-2027', 'season_type': 'Regular Season',
                   'predictions': {'pre_game': prediction}}
        response = write('response.json', {'late': fixture})
        capture = dict(date='2026-11-06', model=model, snapshot=db, response=response, attestation=attestation)
        receipt = root / '2026-11-06.receipt.json'
        clock('2026-11-06T13:00:00')
        run('capture', 'receipt must be sealed before earliest tip', **capture)
        clock('2026-11-06T12:01:00')
        for changes, message in [
            ({'url': url + '&predictor=tree'}, 'expected the registered HTTPS /api/games?date= URL without overrides'),
            ({'deployment_id': 'other'}, 'unregistered deployment or unsuccessful HTTP response'),
            ({'http_received_at_utc': '2026-11-06T12:00:01Z'}, 'inputs must be observed after preregistration and by the cutoff and seal'),
            ({'snapshot_at_utc': '2026-11-06T12:00:01Z'}, 'inputs must be observed after preregistration and by the cutoff and seal'),
        ]:
            write('attestation.json', attest | changes)
            run('capture', message, **capture)
            assert not receipt.exists()
            assert db.read_bytes() == before and plan.read_bytes() == registered
        write('attestation.json', attest)
        for patch, message in [
            ({'home_team': 'C'}, 'API fixture drift: late'),
            ({'status': 2}, 'API fixture is not scheduled: late'),
        ]:
            write('response.json', {'late': fixture | patch})
            run('capture', message, **capture)
            assert not receipt.exists()
        prediction['prediction_datetime'] = '2026-11-06 12:00:01'
        write('response.json', {'late': fixture})
        run('capture', 'API prediction is later than HTTP receipt: late', **capture)
        prediction['prediction_datetime'] = '2026-11-06 11:59:00'
        prediction['prediction_set']['pred_home_win_pct'] = 1.01
        write('response.json', {'late': fixture})
        run('capture', 'invalid probability: late API', **capture)
        assert not receipt.exists()
        prediction['prediction_set']['pred_home_win_pct'] = .25
        write('response.json', {'late': fixture})
        run('capture', **capture)
        saved = receipt.read_bytes()
        report = read(receipt)
        score = candidate.score_snapshot(db, candidate.load_model(model), date(2026, 11, 6))
        score_hash = sha256(json.dumps(score, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        assert (report['candidate_schema'], report['candidate_provenance'], report['cutoff_utc']) == (
            score['schema'], score['provenance'], '2026-11-06T12:00:00+00:00')
        assert report['sha256'] == {
            'plan': digest(plan), 'model': digest(model), 'snapshot': digest(db), 'response': digest(response),
            'attestation': digest(attestation), 'candidate_score': score_hash,
        }
        early, late = report['targets']
        assert (early['game_id'], early['p_home'], early['api_p_home'], early['api_missing']) == (
            'early', None, None, 'game_absent')
        assert (late['game_id'], late['api_p_home'], late['api_prediction_at_utc']) == (
            'late', .25, '2026-11-06T11:59:00+00:00')
        assert 0 <= late['p_home'] <= 1
        run('capture', 'output already exists', **capture)
        assert receipt.read_bytes() == saved

        final = {k: late[k] for k in ('game_id', 'home', 'away', 'tip_utc')} | {
            'status': 'final', 'home_score': 110, 'away_score': 100,
        }
        finals = write('finals.json', [final])
        output = root / 'settled.json'
        run('settle', 'settlement must be after the registered window', finals=finals, out=output)
        clock('2026-11-08T05:00:00')
        write('finals.json', [final | {'tip_utc': '2026-11-07T00:01:00Z'}])
        run('settle', 'final fixture drift: late', finals=finals, out=output)
        assert not output.exists()
        write('finals.json', [final | {'status': 'scheduled'}])
        run('settle', 'expected an explicit untied final: late', finals=finals, out=output)
        assert not output.exists()
        write('finals.json', [final])
        run('settle', finals=finals, out=output)
        settled = read(output)
        assert settled['coverage'] == {'targets': 2, 'missing_candidate': 1, 'missing_api': 1, 'unresolved': 1,
                                       'matched_forecasts': 1, 'paired_finals': 1}
        assert settled['missing_receipt_dates_et'] == ['2026-11-07']
        assert settled['unresolved_game_ids'] == ['early']
        metrics = settled['paired_metrics']['api']
        assert (metrics['n'], metrics['log_loss'], metrics['brier'], metrics['accuracy']) == pytest.approx(
            (1, 1.3862943611198906, .5625, 0))
        assert metrics['reliability'] == [{'bin': 2, 'n': 1, 'mean_probability': .25, 'home_win_rate': 1.0}]
        assert settled['paired_log_loss']['week_blocks'] == 1
        assert settled['paired_log_loss']['comparisons']['candidate_minus_api']['interval_95'] is None
        assert db.read_bytes() == before and plan.read_bytes() == registered and receipt.read_bytes() == saved
