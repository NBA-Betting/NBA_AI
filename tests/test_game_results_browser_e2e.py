"""
Browser E2E for finished games and newly published models.

- A finished game shows both teams' scores in the games list, and its detail
  modal shows the result, each team's top scorers and the play-by-play.
- A model that publishes only win probabilities (like Rouse) is listed in the
  results dashboard as soon as it has a graded pre-game prediction.

Runs against a temporary database; needs Playwright with Chromium:
    PLAYWRIGHT_BROWSERS_PATH=0 pytest tests/test_game_results_browser_e2e.py
"""

import json
import os
import sqlite3
from contextlib import closing
from datetime import timedelta
from threading import Thread

import pytest
from werkzeug.serving import make_server

SCHEMA = """
CREATE TABLE Games (game_id TEXT PRIMARY KEY, date_time_utc TEXT NOT NULL,
    home_team TEXT NOT NULL, away_team TEXT NOT NULL, status INTEGER NOT NULL,
    status_text TEXT, season TEXT NOT NULL, season_type TEXT NOT NULL,
    pre_game_data_finalized BOOLEAN NOT NULL DEFAULT 0,
    game_data_finalized BOOLEAN NOT NULL DEFAULT 0,
    boxscore_data_finalized BOOLEAN NOT NULL DEFAULT 0);
CREATE TABLE GameStates (game_id TEXT, play_id INTEGER, game_date TEXT, home TEXT,
    away TEXT, clock TEXT, period INTEGER, home_score INTEGER, away_score INTEGER,
    total INTEGER, home_margin INTEGER, is_final_state BOOLEAN, players_data TEXT,
    PRIMARY KEY (game_id, play_id));
CREATE TABLE PbP_Logs (game_id TEXT, play_id INTEGER, log_data TEXT,
    PRIMARY KEY (game_id, play_id));
CREATE TABLE Predictions (game_id TEXT, predictor TEXT, prediction_datetime TEXT,
    prediction_set TEXT, PRIMARY KEY (game_id, predictor));
CREATE TABLE Betting (game_id TEXT PRIMARY KEY, espn_opening_spread REAL,
    espn_closing_spread REAL, covers_closing_spread REAL,
    espn_closing_ml_home INTEGER, espn_closing_ml_away INTEGER);
CREATE TABLE Teams (team_id TEXT PRIMARY KEY, abbreviation TEXT, abbreviation_normalized TEXT,
    full_name TEXT, full_name_normalized TEXT, short_name TEXT, short_name_normalized TEXT,
    alternatives TEXT, alternatives_normalized TEXT);
INSERT INTO Teams VALUES ('1610612738', 'BOS', 'bos', 'Boston Celtics', 'boston celtics',
    'Celtics', 'celtics', '[]', '[]');
INSERT INTO Teams VALUES ('1610612752', 'NYK', 'nyk', 'New York Knicks', 'new york knicks',
    'Knicks', 'knicks', '["NY"]', '["ny"]');
"""

GAME = "0022600100"
PLAYERS = {
    "home": {"1628369": {"name": "J. Tatum", "points": 31}, "1627759": {"name": "J. Brown", "points": 22}},
    "away": {"1628973": {"name": "J. Brunson", "points": 28}, "1626157": {"name": "K. Towns", "points": 17}},
}


@pytest.fixture
def results_server(tmp_path, monkeypatch):
    from src import database, utils
    from src.utils import determine_current_season, get_utc_now
    from src.web_app import app as web
    from src.web_app import dashboard

    db_path = tmp_path / "games.sqlite"
    tip = get_utc_now().replace(hour=0, minute=30, second=0, microsecond=0) - timedelta(days=2)
    tip_str = tip.strftime("%Y-%m-%dT%H:%M:%SZ")
    predicted = (tip - timedelta(hours=3)).strftime("%Y-%m-%d %H:%M:%S")
    with closing(sqlite3.connect(db_path)) as db, db:
        db.executescript(SCHEMA)
        db.execute(
            "INSERT INTO Games VALUES (?, ?, 'BOS', 'NYK', 3, 'Final', ?, 'Regular Season', 1, 1, 1)",
            (GAME, tip_str, determine_current_season()),
        )
        db.execute(
            "INSERT INTO GameStates VALUES (?, 500, ?, 'BOS', 'NYK', 'PT00M00.00S', 4, 120, 99, 219, 21, 1, ?)",
            (GAME, tip.date().isoformat(), json.dumps(PLAYERS)),
        )
        for play_id, home, away, text in [(1, 0, 0, "Start of 1st Period"),
                                          (500, 120, 99, "Game End")]:
            db.execute("INSERT INTO PbP_Logs VALUES (?, ?, ?)", (GAME, play_id, json.dumps(
                {"period": 4 if play_id > 1 else 1, "clock": "PT00M00.00S" if play_id > 1 else "PT12M00.00S",
                 "scoreHome": home, "scoreAway": away, "description": text})))
        db.execute("INSERT INTO Betting VALUES (?, -4.5, -5.5, NULL, -220, 180)", (GAME,))
        for predictor, prediction_set in [
            ("Tree", {"pred_home_score": 114.0, "pred_away_score": 106.0, "pred_home_win_pct": 0.68}),
            ("Rouse", {"pred_home_win_pct": 0.73}),  # probability-only model
        ]:
            db.execute("INSERT INTO Predictions VALUES (?, ?, ?, ?)",
                       (GAME, predictor, predicted, json.dumps(prediction_set)))

    monkeypatch.setattr(database, "DB_PATH", str(db_path))
    monkeypatch.setattr(web, "DB_PATH", str(db_path))
    monkeypatch.setattr(utils.NBATeamConverter, "absolute_db_path", str(db_path))
    monkeypatch.setattr(dashboard, "LIVE_PREDICTIONS_START", "2000-01-01")
    monkeypatch.setattr(dashboard, "BACKTESTS_DIR", tmp_path / "no-backtests")
    server = make_server("127.0.0.1", 0, web.create_app("Tree"))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", tip
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.fixture
def browser_page():
    playwright = pytest.importorskip("playwright.sync_api")
    with playwright.sync_playwright() as driver:
        channel = os.environ.get("PLAYWRIGHT_CHANNEL")
        browser = driver.chromium.launch(**({"channel": channel} if channel else {}))
        page = browser.new_page(viewport={"width": 1280, "height": 900})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        yield playwright.expect, page, errors
        browser.close()


def test_finished_game_shows_home_and_away_in_list_and_detail(results_server, browser_page):
    url, tip = results_server
    expect, page, errors = browser_page
    from src.utils import utc_to_user_tz

    # Ask for the game's local date in the browser's (and server's) timezone
    local_date = utc_to_user_tz(tip, None).strftime("%Y-%m-%d")
    page.goto(f"{url}/?date={local_date}")

    row = page.locator(f'#gamesTableBody tr[data-game-id="{GAME}"]')
    expect(row).to_contain_text("Final")
    expect(row).to_contain_text("Boston")
    expect(row).to_contain_text("New York")
    expect(row.locator("td").nth(4)).to_have_text("120")
    expect(row.locator("td").nth(5)).to_have_text("99")

    row.click()
    modal = page.locator("#gameDetailsModal")
    expect(modal).to_be_visible()
    expect(page.locator("#gameDetailsModalLabel")).to_contain_text("120 - 99")
    expect(modal.locator("#templateResultSection")).to_be_visible()
    expect(modal.locator("#templateActualMargin")).to_have_text("BOS by 21")
    expect(modal.locator("#homeTeamPlayers")).to_contain_text("J. Tatum")
    expect(modal.locator("#homeTeamPlayers")).to_contain_text("31 PTS")
    expect(modal.locator("#awayTeamPlayers")).to_contain_text("J. Brunson")
    expect(modal.locator("#awayTeamPlayers")).to_contain_text("28 PTS")
    expect(modal.locator("#homeTeamHeader")).to_have_text("BOS")
    expect(modal.locator("#awayTeamHeader")).to_have_text("NYK")
    expect(modal.locator("#playByPlayBody")).to_contain_text("Game End")
    assert errors == []


def test_probability_only_model_appears_in_dashboard(results_server, browser_page):
    url, _ = results_server
    expect, page, errors = browser_page

    page.goto(f"{url}/dashboard")
    expect(page.locator("#dashboardContent")).to_be_visible()
    predictors = page.locator("#predictorSelect option")
    expect(predictors).to_have_text(["Rouse", "Tree"])

    page.locator("#predictorSelect").select_option("Rouse")
    expect(page.locator("#predictorSelect")).to_have_value("Rouse")
    expect(page.locator("#brier")).not_to_have_text("")
    expect(page.locator("#brier")).not_to_have_text("-")
    expect(page.locator("#maeGap")).to_have_text("-")
    expect(page.locator("#maeDetail")).to_contain_text("win probabilities only")
    expect(page.locator("#atsDetail")).to_contain_text("no spread predictions")
    expect(page.locator("#comparisonBody")).to_contain_text("Rouse")
    expect(page.locator("#gamesTableBody")).to_contain_text("BOS")
    assert errors == []
