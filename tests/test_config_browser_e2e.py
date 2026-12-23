"""Live Flask + worker controls with disposable SQLite and real Ridge inference."""

from contextlib import closing
from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
from threading import Thread

import pytest
from werkzeug.serving import make_server


@pytest.fixture
def config_server(tmp_path, monkeypatch):
    from src import database
    from src.config_runtime import updates
    from src.forecast_runtime import app as composition
    from src.predictions.features import FEATURE_NAMES
    from src.utils import determine_current_season
    from src.web_app import app as web

    path = tmp_path / 'config.sqlite'
    season = determine_current_season()
    now = datetime.now(timezone.utc)
    tip = (now + timedelta(days=2)).strftime('%Y-%m-%dT%H:%M:%SZ')
    values = dict.fromkeys(FEATURE_NAMES, 105.0)
    with closing(sqlite3.connect(path)) as db, db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        db.executescript('''
            CREATE TABLE Games (game_id TEXT PRIMARY KEY, date_time_utc TEXT, season TEXT,
                status INTEGER, season_type TEXT, status_text TEXT, home_team TEXT, away_team TEXT);
            CREATE TABLE Features (game_id TEXT, feature_set TEXT);
            CREATE TABLE GameStates (game_id TEXT, home_score INTEGER, away_score INTEGER, is_final_state INTEGER);
            CREATE TABLE Betting (game_id TEXT, espn_current_spread REAL, espn_current_total REAL);
            CREATE TABLE Predictions (game_id TEXT, predictor TEXT, prediction_datetime TEXT,
                prediction_set TEXT, PRIMARY KEY (game_id,predictor));
        ''')
        for number in range(100):
            date, historical_season = (('2025-03-01', '2024-2025') if number < 64 else ('2026-03-01', '2025-2026'))
            gid = f'002250{number:04d}'
            db.execute("INSERT INTO Games VALUES (?, ?, ?, 3, 'Regular Season', 'Final', 'BOS', 'NYK')",
                       (gid, date, historical_season))
            db.execute('INSERT INTO Features VALUES (?, ?)', (gid, json.dumps({**values, 'Home_PPG': 95 + number % 17})))
            db.execute('INSERT INTO GameStates VALUES (?, ?, ?, 1)', (gid, 114 + number % 9, 98 + number % 7))
        db.execute("INSERT INTO Games VALUES ('0022600444', ?, ?, 1, 'Regular Season', 'Scheduled', 'BOS', 'NYK')",
                   (tip, season))
        db.execute("INSERT INTO Features VALUES ('0022600444', ?)", (json.dumps(values),))

    monkeypatch.setenv('DATABASE_PATH', str(path))
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('MKL_NUM_THREADS', '1')
    monkeypatch.setattr(database, 'DB_PATH', str(path))
    monkeypatch.setattr(web, 'DB_PATH', str(path))
    monkeypatch.setitem(web.config['database'], 'path', str(path))
    if hasattr(composition, 'DB_PATH'):
        monkeypatch.setattr(composition, 'DB_PATH', str(path))
    monkeypatch.setattr(composition, '_PRIVATE_ROOT', tmp_path / 'jobs')
    updates_started = []

    class OfflineRefresh:
        def __init__(self, *, season):
            assert season == 'Current'

        def run_data_update(self):
            # Strict seam: prove the worker invokes only the fixed data entry
            # point while avoiding live external NBA feeds in a browser test.
            updates_started.append(datetime.now(timezone.utc))
            return {'status': 'success', 'errors': [], 'warnings': []}

    monkeypatch.setattr(updates, 'PipelineOrchestrator', OfflineRefresh)
    app = web.create_app('Linear')
    runtime = app.extensions['forecast']
    runtime.start()
    server = make_server('127.0.0.1', 0, app)
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', path, updates_started
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        runtime.close()


def test_config_builds_private_draft_then_publishes_and_schedules(request):
    playwright = pytest.importorskip('playwright.sync_api')
    url, path, updates_started = request.getfixturevalue('config_server')
    with playwright.sync_playwright() as driver:
        channel = os.environ.get('PLAYWRIGHT_CHANNEL')
        browser = driver.chromium.launch(**({'channel': channel} if channel else {}))
        api = driver.request.new_context(base_url=url, extra_http_headers={'Origin': url})
        page = browser.new_page(viewport={'width': 390, 'height': 860}, reduced_motion='reduce')
        page.route('https://cdn.jsdelivr.net/**', lambda route: route.abort())
        response = page.goto(f'{url}/config', wait_until='domcontentloaded')
        assert response.status == 200
        for section in ('Update Data', 'Scheduled', 'Forecast'):
            playwright.expect(page.get_by_role('link', name=section, exact=True)).to_be_visible()
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')

        def action(name, **params):
            response = api.post('/api/config/actions', data={'action': name, 'params': params})
            assert response.status in (200, 202), (name, response.status, response.text())
            return response.json()

        def wait_job(run_id):
            job = page.evaluate('''async id => {
                const deadline = Date.now() + 60000;
                do {
                    const response = await fetch(`/api/forecast/jobs/${id}`);
                    if (!response.ok) throw new Error(await response.text());
                    const result = await response.json();
                    if (['succeeded', 'failed', 'interrupted'].includes(result.state)) return result;
                    await new Promise(resolve => setTimeout(resolve, 300));
                } while (Date.now() < deadline);
                throw new Error(`Job did not finish: ${id}`);
            }''', run_id)
            assert job['state'] == 'succeeded', job

        def results(run_id):
            response = api.get(f'/api/config/results/{run_id}')
            assert response.status == 200, response.text()
            return response.json()

        def click_action(label, action_name, status=202):
            with page.expect_response(lambda r: r.url.endswith('/api/config/actions')
                                      and r.request.method == 'POST') as pending:
                page.get_by_role('button', name=label, exact=True).click(timeout=12_000)
            response = pending.value
            assert response.request.post_data_json['action'] == action_name
            assert response.status == status, response.text()
            return response.json(), response.request.post_data_json['params']

        update, _ = click_action('Update now', 'update')
        wait_job(update['run_id'])
        assert len(updates_started) == 1
        page.get_by_role('link', name='Scheduled', exact=True).click()
        page.get_by_label('First date (ET)').fill('2099-01-31')
        page.get_by_label('Time (ET)', exact=True).fill('09:00')
        page.get_by_label('Repeat').select_option('monthly')
        created, _ = click_action('Save schedule', 'schedule-create', 200)
        schedule_id = created['schedule']['id']
        page.get_by_role('button', name='Edit', exact=True).click()
        page.get_by_label('Time (ET)', exact=True).fill('10:30')
        edited, _ = click_action('Save schedule', 'schedule-edit', 200)
        assert edited['schedule']['time'] == '10:30'
        paused, _ = click_action('Pause', 'schedule-pause', 200)
        assert paused['schedule']['state'] == 'paused'
        resumed, _ = click_action('Resume', 'schedule-resume', 200)
        assert resumed['schedule']['id'] == schedule_id and resumed['schedule']['state'] == 'active'
        page.on('dialog', lambda dialog: dialog.accept())
        removed, _ = click_action('Delete', 'schedule-delete', 200)
        assert removed == {'schedule': None}
        page.get_by_role('link', name='Forecast', exact=True).click()
        prepare, params = click_action('Prepare data', 'prepare')
        assert params['cutoff_date'] == '2026-03-31'
        assert params['val_season'] == '2025-2026'
        prepare = prepare['run_id']
        wait_job(prepare)
        assert results(prepare)['prepared']['ready'] is True
        page.reload(wait_until='domcontentloaded')
        linear_checkbox = page.get_by_role('checkbox', name='Linear', exact=False)
        playwright.expect(linear_checkbox).to_be_enabled(timeout=12_000)
        rouse = page.get_by_role('checkbox', name='Rouse Adapted (experimental)', exact=True)
        playwright.expect(rouse).to_be_visible()
        # Every available model starts checked; Rouse included.
        for label in ('Baseline', 'Tree', 'MLP'):
            box = page.get_by_role('checkbox', name=label, exact=True)
            playwright.expect(box).to_be_enabled()
            playwright.expect(box).to_be_checked()
        playwright.expect(linear_checkbox).to_be_checked()
        playwright.expect(rouse).to_be_checked()
        standard = page.get_by_role('checkbox', name='Select all models', exact=True)
        playwright.expect(standard).to_be_checked()
        # Unchecking one model sticks across re-renders and clears select-all.
        rouse.uncheck()
        playwright.expect(standard).not_to_be_checked()
        page.get_by_label('Validation season').dispatch_event('input')
        playwright.expect(rouse).not_to_be_checked()
        playwright.expect(linear_checkbox).to_be_checked()
        standard.check()
        playwright.expect(rouse).to_be_checked()
        standard.uncheck()
        playwright.expect(linear_checkbox).not_to_be_checked()
        playwright.expect(rouse).not_to_be_checked()
        tree = page.get_by_role('checkbox', name='Tree', exact=True)
        playwright.expect(tree).to_have_count(1)
        # Runtime availability varies; when installed, inspect and edit the
        # real catalog-backed control without launching another trainer.
        if tree.is_enabled():
            tree.check()
            page.locator('#config-settings-tree').locator('..').get_by_text('Technical details').click()
            trials = page.get_by_label('Tree tuning trials')
            playwright.expect(trials).to_have_value('50')
            trials.fill('4')
            tree.uncheck()
            playwright.expect(trials).to_be_disabled()
        linear_checkbox.check()
        season_field = page.get_by_label('Validation season', exact=True)
        playwright.expect(season_field).to_have_value('2025-2026')
        season_options = page.locator('#config-validation-options option')
        playwright.expect(season_options).to_have_count(2)
        assert season_options.evaluate_all('(options) => options.map(option => option.value)') == ['2024-2025', '2025-2026']
        season_field.fill('2024-2025')
        playwright.expect(page.get_by_role('button', name='Train selected models')).to_be_disabled()
        playwright.expect(page.locator('#config-prepare-state')).to_contain_text('changed')
        season_field.fill('2025-2026')
        training, params = click_action('Train selected models', 'train')
        assert params['prepared_run_id'] == prepare and params['models'] == ['linear']
        model_run = training['jobs'][0]['run_id']
        wait_job(model_run)
        assert results(model_run)['training']['metrics']['n_samples'] == 36
        playwright.expect(page.locator('#config-training-log')).to_contain_text('Linear', timeout=12_000)
        playwright.expect(page.locator('#config-training-log li').first).to_be_visible()

        predictor = page.locator('#config-predictor')
        linear = predictor.locator('option').filter(has_text='Linear').first
        playwright.expect(linear).to_have_count(1, timeout=12_000)
        predictor.select_option(value=linear.get_attribute('value'))
        generated, params = click_action('Generate predictions', 'generate')
        assert params['model'] == 'Linear' and params['run_id'] == model_run
        draft = generated['run_id']
        wait_job(draft)
        saved = results(draft)
        assert saved['draft']['model_version'] == model_run
        assert len(saved['draft']['predictions']) == 1
        assert saved['publication'] is None
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT COUNT(*) FROM Predictions').fetchone() == (0,)

        preview = page.locator('#config-prediction-history')
        playwright.expect(preview.get_by_text('BOS win chance')).to_be_visible(timeout=5_000)
        playwright.expect(preview.get_by_text('NYK win chance')).to_be_visible(timeout=5_000)
        publication, params = click_action('Publish predictions', 'publish')
        assert params['draft_id'] == draft
        wait_job(publication['run_id'])
        assert results(draft)['publication']['published_count'] == 1
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT game_id, predictor FROM Predictions').fetchall() == [('0022600444', 'Linear')]

        browser.close()
        # The backend must claim a missed occurrence even with no browser.
        scheduled = action('schedule-create', date='2020-01-01', time='09:00', frequency='once')['schedule']
        deadline = datetime.now(timezone.utc) + timedelta(seconds=30)
        while datetime.now(timezone.utc) < deadline:
            history = api.get(f"/api/config/schedules/{scheduled['id']}/history").json()['history']
            if history and history[-1].get('state') == 'succeeded':
                break
            from time import sleep
            sleep(0.25)
        else:
            pytest.fail('Backend failed to run the occurrence with the browser closed')
        assert len(updates_started) == 2
        api.dispose()
