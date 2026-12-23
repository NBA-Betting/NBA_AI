"""Browser E2E for the games page model selector (probability-only Rouse).

    PLAYWRIGHT_BROWSERS_PATH=0 pytest tests/test_games_predictor_browser_e2e.py
"""

from datetime import timedelta
from threading import Thread

import pytest
from werkzeug.serving import make_server

from tests.test_game_results_browser_e2e import GAME, browser_page  # noqa: F401
from tests.test_games_predictor_selector import PREDICTIONS, seed


@pytest.fixture
def games_server(tmp_path, monkeypatch):
    from src import database, utils
    from src.web_app import app as web

    db_path = tmp_path / "games.sqlite"
    tip = seed(db_path, PREDICTIONS)
    monkeypatch.setattr(database, "DB_PATH", str(db_path))
    monkeypatch.setattr(web, "DB_PATH", str(db_path))
    monkeypatch.setattr(utils.NBATeamConverter, "absolute_db_path", str(db_path))
    server = make_server("127.0.0.1", 0, web.create_app("Tree"))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", utils.utc_to_user_tz(tip, None)
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_model_selector_drives_list_modal_and_date_navigation(games_server, browser_page):  # noqa: F811
    url, local_tip = games_server
    expect, page, errors = browser_page
    date = local_tip.strftime("%Y-%m-%d")
    page.goto(f"{url}/?date={date}")

    select = page.locator("#predictorSelect")
    expect(select.locator("option")).to_have_text(["Rouse", "Tree"])
    expect(select).to_have_value("Tree")
    row = page.locator(f'#gamesTableBody tr[data-game-id="{GAME}"]')
    expect(row.locator("td").nth(6)).to_contain_text("BOS by")
    expect(row.locator("td").nth(7)).to_contain_text("68%")

    select.select_option("Rouse")
    expect(row.locator("td").nth(6)).to_have_text("-")
    expect(row.locator("td").nth(7)).to_contain_text("73%")
    assert "predictor=Rouse" in page.url

    row.click()
    modal = page.locator("#gameDetailsModal")
    expect(modal.locator("#templatePredictedWinPct")).to_have_text("73%")
    expect(modal.locator("#templatePredictedSpread")).to_have_text("-")
    modal.locator(".btn-close").click()
    expect(modal).to_be_hidden()

    page.get_by_label("Previous day").click()
    expect(page).to_have_url(f"{url}/?date={(local_tip - timedelta(days=1)):%Y-%m-%d}&predictor=Rouse")
    expect(page.locator("#predictorSelect")).to_have_value("Rouse")

    page.goto(f"{url}/?date={date}&predictor=Rouse")  # reload keeps the choice
    expect(page.locator("#predictorSelect")).to_have_value("Rouse")
    expect(row.locator("td").nth(7)).to_contain_text("73%")
    assert errors == []
