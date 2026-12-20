from pathlib import Path

import pytest
from flask import Flask, render_template


WEB_APP = Path(__file__).resolve().parents[1] / "src" / "web_app"


@pytest.fixture
def app():
    app = Flask(__name__, template_folder=str(WEB_APP / "templates"),
                static_folder=str(WEB_APP / "static"))
    app.add_url_rule("/", "home", lambda: render_template("base.html"))
    app.add_url_rule("/dashboard", "dashboard.dashboard_page",
                     lambda: render_template("base.html"))
    return app


def test_existing_nav_without_forecast_registration(app):
    client = app.test_client()
    for path, active_label in (("/", "Games"), ("/dashboard", "Dashboard")):
        response = client.get(path)
        assert response.status_code == 200
        assert f'class="nav-link active"\n                    href="{path}">{active_label}</a>' in response.get_data(as_text=True)
        assert b">Forecast</a>" not in response.data
    assert client.get("/forecast").status_code == 404


def test_forecast_page_registration_and_nav(app):
    from src.web_app.forecast import forecast_bp

    app.register_blueprint(forecast_bp)
    client = app.test_client()
    response = client.get("/forecast")
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert '<h1>Forecast</h1>' in page
    assert 'aria-current="page"' in page
    assert 'href="/forecast"' in page
    assert 'href="/forecast">Forecast</a>' in client.get("/").get_data(as_text=True)
    assert 'aria-current="page"' not in client.get("/").get_data(as_text=True)
    assert client.post("/forecast").status_code == 405


def test_forecast_page_exposes_accessible_sections_and_serves_assets(app):
    from src.web_app.forecast import forecast_bp

    app.register_blueprint(forecast_bp)
    client = app.test_client()
    page = client.get("/forecast").get_data(as_text=True)
    for fragment in (
        'id="forecast-training"', 'id="forecast-prediction"',
        'for="forecast-job-select"', '<select id="forecast-job-select"',
        'for="forecast-progress"', '<progress id="forecast-progress" max="100"',
        'id="forecast-catalog-status" role="status"',
        'id="forecast-submit-error" role="alert"',
        'id="forecast-activate" type="button"',
    ):
        assert fragment in page
    for asset in ("/static/css/forecast.css", "/static/js/forecast.js"):
        assert asset in page
        assert client.get(asset).status_code == 200
