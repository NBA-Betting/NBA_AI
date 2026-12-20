import json
import re
import sqlite3
from threading import Event
from time import monotonic, sleep

import pytest
from flask import Flask


BASE = '/api/forecast/jobs'
ORIGIN = {'Origin': 'http://localhost'}
PAYLOAD = {'operation': 'train', 'params': {'epochs': 2}}


@pytest.fixture
def api(tmp_path):
    from src.forecast_jobs import ForecastJobService, Operation, create_forecast_api

    def validate(params):
        if set(params) != {'epochs'} or type(params['epochs']) is not int or not 1 <= params['epochs'] <= 5:
            raise ValueError('private validator detail')
        return params['epochs']

    services = []

    def setup(handler, start=True, validator=validate):
        service = ForecastJobService(tmp_path, {'train': Operation(validator, handler)})
        services.append(service)
        if start:
            service.start()
        app = Flask(__name__)
        app.register_blueprint(create_forecast_api(service))
        return app.test_client(), service

    yield setup
    for service in reversed(services):
        service.close()


def post(client, **kwargs):
    return client.post(BASE, **({'json': PAYLOAD, 'headers': ORIGIN} | kwargs))


def wait(client, run_id, state):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        response = client.get(f'{BASE}/{run_id}')
        assert response.status_code == 200
        data = response.get_json()
        if data['state'] == state:
            return data
        sleep(0.01)
    pytest.fail(f'Expected {state}, got {data}')


def test_serial_jobs_and_restart(api, tmp_path):
    launched, release = Event(), Event()
    roots = []

    def train(ctx, epochs):
        roots.append(ctx.root)
        assert epochs == 2
        ctx.progress(50)
        for _ in range(70):
            ctx.log('epoch done\n' + 'x' * 300)
        launched.set()
        assert release.wait(5)
        (ctx.root / 'artifact').write_text('stub', encoding='utf-8')

    client, service = api(train)
    try:
        accepted = post(client)
        assert accepted.status_code == 202
        first = accepted.get_json()['run_id']
        assert launched.wait(4)
        second_response = post(client)
        assert second_response.status_code == 202
        second = second_response.get_json()['run_id']
        assert first != second
        assert wait(client, second, 'queued')['progress'] == 0
        running = wait(client, first, 'running')
        assert running['progress'] == 50
        assert len(running['logs']) == 50
        assert all(len(line) == 256 and '\n' not in line for line in running['logs'])
    finally:
        release.set()
    done = wait(client, first, 'succeeded')
    assert done['progress'] == 100
    wait(client, second, 'succeeded')
    assert roots == [tmp_path / 'runs' / first, tmp_path / 'runs' / second]
    assert all((root / 'artifact').is_file() for root in roots)
    service.close()
    restarted, _ = api(lambda *_: pytest.fail('terminal jobs must not run again'))
    assert restarted.get(f'{BASE}/{first}').get_json() == done
    assert {job['run_id'] for job in restarted.get(BASE).get_json()['jobs']} == {first, second}


@pytest.mark.parametrize('overrides', [
    {'headers': {}},
    {'headers': {'Origin': 'http://localhost:8888'}},
    {'headers': {'Origin': 'https://localhost'}},
    {'headers': {'Origin': 'null'}},
    {'headers': {'Origin': 'http://other.test', 'X-Forwarded-Host': 'other.test'}},
    {'base_url': 'http://other.test', 'headers': {'Origin': 'http://other.test'}},
    {'environ_overrides': {'HTTP_HOST': 'localhost:bad'}},
    {'environ_overrides': {'REMOTE_ADDR': '192.0.2.1'},
     'headers': ORIGIN | {'X-Forwarded-For': '127.0.0.1'}},
])
def test_unsafe_writes_rejected(api, overrides):
    client, _ = api(lambda *_: pytest.fail('unsafe job ran'))
    response = post(client, **overrides)
    assert (response.status_code, response.get_json()) == (403, {'error': 'unsafe_request'})
    assert client.get(BASE).get_json() == {'jobs': []}


def test_reads_local_only_and_do_not_start_worker(api, tmp_path):
    client, _ = api(lambda *_: pytest.fail('read triggered a job'), start=False)
    for path in (BASE, f'{BASE}/missing'):
        for kwargs in ({'base_url': 'http://not-local.test'},
                       {'environ_overrides': {'REMOTE_ADDR': '192.0.2.3'}}):
            response = client.get(path, **kwargs)
            assert (response.status_code, response.get_json()) == (403, {'error': 'unsafe_request'})
    response = client.get(f'{BASE}/missing')
    assert (response.status_code, response.get_json()) == (404, {'error': 'not_found'})
    assert client.get(BASE).get_json() == {'jobs': []}
    response = post(client)
    assert (response.status_code, response.get_json()) == (503, {'error': 'unavailable'})
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(('request_args', 'status', 'error'), [
    ({'json': {'operation': 'shell', 'params': {}}}, 400, 'invalid_job'),
    ({'json': {'operation': 'train', 'params': {'epochs': True}}}, 400, 'invalid_job'),
    ({'json': {'operation': 'train', 'params': {'epochs': 6}}}, 400, 'invalid_job'),
    ({'json': {'operation': 'train', 'params': {'epochs': 2, 'path': '../models'}}}, 400, 'invalid_job'),
    ({'json': {'operation': 'train', 'params': [], 'command': 'oops'}}, 400, 'invalid_job'),
    ({'json': None, 'data': '{', 'content_type': 'application/json'}, 400, 'invalid_job'),
    ({'json': None, 'data': '{}', 'content_type': 'text/plain'}, 415, 'unsupported_media_type'),
    ({'json': None, 'data': ' ' * 17000, 'content_type': 'application/json'}, 413, 'body_too_large'),
])
def test_rejected_inputs_do_not_enqueue(api, request_args, status, error):
    client, _ = api(lambda *_: pytest.fail('invalid job ran'))
    response = post(client, **request_args)
    assert (response.status_code, response.get_json()) == (status, {'error': error})
    assert client.get(BASE).get_json() == {'jobs': []}


def validate_label(params):
    if set(params) != {'label'} or not isinstance(params['label'], str):
        raise ValueError('expected a string label')
    return params['label']


def test_utf8_json_under_wire_limit_is_accepted(api):
    label = 'é' * 4000
    body = json.dumps({'operation': 'train', 'params': {'label': label}}, ensure_ascii=False).encode('utf-8')
    assert len(body) == 8047
    received = []
    client, _ = api(lambda _, value: received.append(value), validator=validate_label)
    response = post(client, json=None, data=body, content_type='application/json')
    assert response.status_code == 202
    result = response.get_json()
    assert set(result) == {'run_id'}
    assert re.fullmatch(r'[0-9a-f]{32}', result['run_id'])
    wait(client, result['run_id'], 'succeeded')
    assert received == [label]


@pytest.mark.parametrize('invalid_label', [b'\xff', br'\ud800'])
def test_invalid_utf8_or_unpaired_surrogate_is_rejected(api, invalid_label):
    client, _ = api(lambda *_: pytest.fail('invalid Unicode job ran'), validator=validate_label)
    body = b'{"operation":"train","params":{"label":"' + invalid_label + b'"}}'
    response = post(client, json=None, data=body, content_type='application/json')
    assert (response.status_code, response.get_json()) == (400, {'error': 'invalid_job'})
    assert client.get(BASE).get_json() == {'jobs': []}


def test_direct_submission_keeps_utf8_byte_limit(api):
    from src.forecast_jobs import InvalidJob

    client, service = api(lambda *_: pytest.fail('oversized job ran'), validator=validate_label)
    with pytest.raises(InvalidJob):
        service.submit('train', {'label': 'é' * 8192})
    assert client.get(BASE).get_json() == {'jobs': []}


def test_failure_is_sanitized_and_worker_continues(api):
    calls = []

    def run(ctx, epochs):
        calls.append(epochs)
        if len(calls) == 1:
            raise RuntimeError(f'private path: {ctx.root}')

    client, _ = api(run)
    first = post(client, base_url='http://[::1]:8765', headers={'Origin': 'http://[::1]:8765'},
                 environ_overrides={'REMOTE_ADDR': '::1'})
    assert first.status_code == 202
    failed = wait(client, first.get_json()['run_id'], 'failed')
    assert failed == {'run_id': failed['run_id'], 'operation': 'train', 'state': 'failed',
                      'progress': 0, 'logs': [], 'error': 'operation_failed'}
    wait(client, post(client).get_json()['run_id'], 'succeeded')
    assert calls == [2, 2]


def test_legacy_jobs_keep_their_public_shape_before_and_after_worker_start(api, tmp_path):
    client, service = api(lambda *_: None, start=False)
    with sqlite3.connect(tmp_path / 'jobs.sqlite3') as db:
        db.execute("""CREATE TABLE jobs (
            run_id TEXT PRIMARY KEY, operation TEXT NOT NULL, params TEXT NOT NULL,
            state TEXT NOT NULL, progress INTEGER NOT NULL, logs TEXT NOT NULL, error TEXT)""")
        db.execute("INSERT INTO jobs VALUES ('legacy', 'train', '{}', 'succeeded', 100, '[]', NULL)")
    expected = {'run_id': 'legacy', 'operation': 'train', 'state': 'succeeded',
                'progress': 100, 'logs': [], 'error': None}
    assert service.get_job('legacy') == expected
    service.start()
    assert service.get_job('legacy') == expected


def test_restart_does_not_retry_interrupted_running_job(api, tmp_path):
    calls = []
    client, service = api(lambda ctx, _: calls.append(ctx.root.name))
    interrupted = post(client).get_json()['run_id']
    wait(client, interrupted, 'succeeded')
    service.close()
    # Simulate the durable state left by termination mid-run and before the next claim.
    queued = 'a' * 32
    with sqlite3.connect(tmp_path / 'jobs.sqlite3') as db:
        db.execute("UPDATE jobs SET state='running', progress=50 WHERE run_id=?", (interrupted,))
        db.execute('INSERT INTO jobs (run_id, operation, params) '
                   'SELECT ?, operation, params FROM jobs WHERE run_id=?', (queued, interrupted))
    client, _ = api(lambda ctx, _: calls.append(ctx.root.name))
    recovered = wait(client, interrupted, 'interrupted')
    assert recovered['error'] == 'worker_interrupted'
    assert recovered['progress'] == 50
    wait(client, queued, 'succeeded')
    assert calls == [interrupted, queued]
