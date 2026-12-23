"""Browser-to-SQLite Forecast smoke test; requires Playwright and Chromium/Edge.

Uses a temporary NBA schedule and a real Ridge training and inference run. The
network refreshes are replaced with no-ops because the fixture owns those data.
"""

import json
import os
import sqlite3
import subprocess
from contextlib import closing
from datetime import timedelta
from threading import Thread
from types import SimpleNamespace

import pytest
from werkzeug.serving import make_server


@pytest.fixture
def forecast_server(tmp_path, monkeypatch):
    from src import database
    from src.forecast_jobs import predictions
    from src.forecast_runtime.app import create_forecast_runtime
    from src.predictions.features import FEATURE_NAMES
    from src.utils import determine_current_season, get_utc_now
    from src.web_app import app as web

    db_path = tmp_path / "games.sqlite"
    season = determine_current_season()
    now = get_utc_now()
    values = dict.fromkeys(FEATURE_NAMES, 105.0)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript("""
            CREATE TABLE Games (game_id TEXT PRIMARY KEY, date_time_utc TEXT, season TEXT,
                status INTEGER, season_type TEXT, status_text TEXT, home_team TEXT, away_team TEXT);
            CREATE TABLE Teams (team_id INTEGER, abbreviation TEXT, full_name TEXT,
                team_name TEXT, name TEXT, city TEXT, nickname TEXT);
            CREATE TABLE Features (game_id TEXT, feature_set TEXT);
            CREATE TABLE Betting (game_id TEXT, espn_current_spread REAL, espn_current_total REAL);
            CREATE TABLE GameStates (game_id TEXT, home_score INTEGER, away_score INTEGER,
                is_final_state INTEGER, game_date TEXT, home TEXT, away TEXT);
            CREATE TABLE Predictions (game_id TEXT, predictor TEXT, prediction_datetime TEXT,
                prediction_set TEXT, PRIMARY KEY (game_id, predictor));
            INSERT INTO Teams VALUES (1, 'BOS', 'Boston Celtics', 'Boston Celtics', 'Boston Celtics', 'Boston', 'Celtics');
            INSERT INTO Teams VALUES (2, 'NYK', 'New York Knicks', 'New York Knicks', 'New York Knicks', 'New York', 'Knicks');
        """)
        for idx in range(100):
            date, year = (('2025-03-01', '2024-2025') if idx < 64 else ('2026-03-01', '2025-2026'))
            game = f'training-{idx}'
            db.execute("INSERT INTO Games VALUES (?, ?, ?, 3, 'Regular Season', 'Final', 'BOS', 'NYK')", (game, date, year))
            db.execute("INSERT INTO Features VALUES (?, ?)", (game, json.dumps({**values, 'Home_PPG': 95 + idx % 17})))
            db.execute("INSERT INTO GameStates VALUES (?, ?, ?, 1, ?, 'BOS', 'NYK')",
                       (game, 114 + idx % 10, 98 + idx % 7, date))
        history = now - timedelta(days=2)
        db.execute("INSERT INTO Games VALUES ('0022600004', ?, ?, 3, 'Regular Season', 'Final', 'BOS', 'NYK')",
                   (history.strftime('%Y-%m-%dT%H:%M:%SZ'), season))
        db.execute("INSERT INTO GameStates VALUES ('0022600004', 120, 99, 1, ?, 'BOS', 'NYK')",
                   (history.date().isoformat(),))
        for game, offset, state in [('tomorrow', 1, 'Scheduled'), ('0022600005', 3, 'Scheduled'),
                                    ('past-tip', -1, 'Scheduled'), ('postponed', 2, 'PPD'),
                                    ('after-window', 7, 'Scheduled')]:
            tip = (now + timedelta(days=offset)).strftime('%Y-%m-%dT%H:%M:%SZ')
            db.execute("INSERT INTO Games VALUES (?, ?, ?, 1, 'Regular Season', ?, 'BOS', 'NYK')", (game, tip, season, state))
            if game != '0022600005':
                db.execute("INSERT INTO Features VALUES (?, ?)", (game, json.dumps(values)))
        db.execute("INSERT INTO Predictions VALUES (?, ?, ?, ?)", ('tomorrow', 'Linear', '2020-01-01',
                   json.dumps({'pred_home_win_pct': 0.01})))

    monkeypatch.setenv('DATABASE_PATH', str(db_path))
    monkeypatch.setattr(database, 'DB_PATH', str(db_path))
    monkeypatch.setattr(web, 'DB_PATH', str(db_path))
    monkeypatch.setenv('OMP_NUM_THREADS', '1')
    monkeypatch.setenv('MKL_NUM_THREADS', '1')
    # Keep the real child interpreter/argv; replace only external inputs and
    # background feature refreshes (the feature rows above are authoritative).
    def local_inputs(argv, **options):
        argv = list(argv)
        script = argv.index('-c') + 1
        prefix = '''
import sys
sys.path.insert(0, sys.argv[1])
from src.database_updater import database_update_manager as data
for name in ('update_injury_data', 'update_betting_lines', 'update_pre_game_data'):
    setattr(data, name, lambda *args, **kwargs: None)
'''
        argv[script] = prefix + argv[script]
        return subprocess.run(argv, **options)

    monkeypatch.setattr(predictions, 'subprocess', SimpleNamespace(
        run=local_inputs, DEVNULL=subprocess.DEVNULL,
    ))
    runtime = create_forecast_runtime(tmp_path / 'jobs')
    runtime.start()
    server = make_server('127.0.0.1', 0, web.create_app('Tree', forecast_runtime=runtime))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f'http://127.0.0.1:{server.server_port}', season, db_path
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
        runtime.close()


def test_published_training_generates_upcoming_games_visible_in_browser(request):
    playwright = pytest.importorskip('playwright.sync_api')
    url, season, db_path = request.getfixturevalue('forecast_server')
    with playwright.sync_playwright() as driver:
        channel = os.environ.get('PLAYWRIGHT_CHANNEL')
        browser = driver.chromium.launch(**({'channel': channel} if channel else {}))
        page = browser.new_page(viewport={'width': 390, 'height': 840})
        page.goto(f'{url}/forecast', wait_until='domcontentloaded')
        upcoming = '/api/forecast/upcoming?season=Current'

        def get_upcoming():
            response = page.request.get(f'{url}{upcoming}')
            assert response.status == 200, response.text()
            return response.json()

        def await_job(run_id):
            data = page.evaluate('''async id => {
                const deadline = Date.now() + 75000;
                do {
                    const response = await fetch(`/api/forecast/jobs/${id}`);
                    if (!response.ok) throw new Error(await response.text());
                    const job = await response.json();
                    if (['succeeded', 'failed'].includes(job.state)) return job;
                    await new Promise(resolve => setTimeout(resolve, 300));
                } while (Date.now() < deadline);
                throw new Error(`Forecast job ${id} did not finish`);
            }''', run_id)
            assert data['state'] == 'succeeded', data

        def run_job(operation, params):
            response = page.request.post(f'{url}/api/forecast/jobs', headers={'Origin': url},
                                         data={'operation': operation, 'params': params})
            assert response.status == 202, response.text()
            run_id = response.json()['run_id']
            await_job(run_id)
            return run_id

        before = get_upcoming()
        assert before['season'] == season
        assert [game['game_id'] for game in before['games']] == ['tomorrow', '0022600005']
        assert before['published_models'] == []
        trained = run_job('train_ridge', {'cutoff_date': '2026-03-31', 'val_season': '2025-2026'})
        assert get_upcoming()['published_models'] == []
        page.get_by_text('Manage models and view recent jobs', exact=True).click()
        job_select = page.get_by_label('Job', exact=True)
        job_select.select_option(trained, timeout=12_000)
        page.once('dialog', lambda dialog: dialog.accept())
        with page.expect_response(lambda r: r.url.endswith('/api/forecast/jobs') and r.request.method == 'POST') as activation:
            page.get_by_role('button', name='Activate training run', exact=True).click()
        assert activation.value.status == 202, activation.value.text()
        await_job(activation.value.json()['run_id'])
        published = get_upcoming()
        assert published['published_models'] == ['Linear']
        assert all(not game['predictions'] for game in published['games'])
        page.reload(wait_until='domcontentloaded')
        generation = page.get_by_role('button', name='Generate predictions', exact=True)
        with page.expect_response(lambda r: r.url.endswith('/api/forecast/jobs') and r.request.method == 'POST') as submitted:
            generation.click()
        assert submitted.value.status == 202, submitted.value.text()
        await_job(submitted.value.json()['run_id'])
        after = get_upcoming()
        assert [game['game_id'] for game in after['games']] == ['tomorrow', '0022600005']
        for game in after['games']:
            prediction, = game['predictions']
            assert prediction['predictor'] == 'Linear'
            assert 0.5 < prediction['home_win_probability'] <= 1
        games = page.locator('#forecast-games')
        playwright.expect(games).to_contain_text('Linear', timeout=12_000)
        playwright.expect(games).to_contain_text('NYK win chance:')
        playwright.expect(games).to_contain_text('BOS win chance:')
        playwright.expect(games).to_contain_text('%')
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
        with closing(sqlite3.connect(db_path)) as db:
            assert db.execute("SELECT 1 FROM Features WHERE game_id = '0022600005'").fetchone() is None
        browser.close()
