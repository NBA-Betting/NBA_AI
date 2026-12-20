import pytest

from tests.test_forecast_page import app


@pytest.mark.parametrize("url,section,title", [
    ("/config", "update", "Update Data"),
    ("/config?section=update", "update", "Update Data"),
    ("/config?section=scheduled", "scheduled", "Scheduled"),
    ("/config?section=forecast", "forecast", "Forecast"),
])
def test_config_section_navigation(app, url, section, title):
    from src.web_app.forecast import forecast_bp

    app.register_blueprint(forecast_bp)
    response = app.test_client().get(url, environ_overrides={"SCRIPT_NAME": "/nba"})
    assert response.status_code == 200
    page = response.get_data(as_text=True)
    assert "<h1>Config</h1>" in page
    assert 'href="/nba/config">Config</a>' in page
    nav = page.split('aria-label="Config sections">', 1)[1].split("</nav>", 1)[0]
    for value, label in (("update", "Update Data"), ("scheduled", "Scheduled"),
                         ("forecast", "Forecast")):
        href = "/nba/config" if value == "update" else f"/nba/config?section={value}"
        current = ' aria-current="page"' if value == section else ""
        assert f'href="{href}"{current}>{label}</a>' in nav
    assert nav.count('aria-current="page"') == 1
    assert '<button' not in nav
    assert 'data-state-url="/nba/api/config/state"' in page
    assert 'data-actions-url="/nba/api/config/actions"' in page
    assert 'data-results-url="/nba/api/config/results/"' in page
    assert 'data-schedules-url="/nba/api/config/schedules/"' in page
    assert '/nba/static/js/config.js' in page
    assert '/nba/static/css/config.css' in page
    assert '/js/forecast.js' not in page
    assert '<progress' not in page
    if section == "forecast":
        assert 'id="config-forecast-workflow"' in page
        assert 'data-upcoming-url="/nba/api/forecast/upcoming?season=Current"' in page
        assert 'href="/nba/forecast"' in page
        assert 'id="forecast-training"' not in page
        assert 'id="forecast-prediction"' not in page
        assert page.count('class="config-stage card"') == 3
        stages = [page.index(f">{step}</h3>") for step in
                  ("Prepare data", "Train and validate", "Predict and publish")]
        assert stages == sorted(stages)
        assert 'type="date" value="2026-03-31"' in page
        assert 'for="config-validation-season">Validation season<' in page
        assert 'list="config-validation-options"' in page
        for model in ("baseline", "linear", "tree", "mlp"):
            assert f'name="models" value="{model}"' in page
        assert "No training required" in page
        for control in ("prepare", "train", "generate", "publish"):
            assert f'id="config-{control}" type="button" disabled' in page
    else:
        assert f'id="config-{section}"' in page
        assert f'id="config-{section}-title"' in page
        assert f'>{title}</h2>' in page
        if section == "update":
            assert 'id="config-update-now" type="button" disabled' in page
            assert "Last successful update:" in page
            assert "Update history" in page
        else:
            assert 'type="date" name="date" required' in page
            assert 'type="time" name="time" required' in page
            for frequency in ("once", "daily", "weekly", "monthly"):
                assert f'<option value="{frequency}">' in page
            assert "Eastern Time" in page
            assert "even when your browser is closed" in page
    for other in {"update", "scheduled"} - {section}:
        assert f'id="config-{other}"' not in page


def test_config_rejects_unknown_sections_and_mutations(app):
    from src.web_app.forecast import forecast_bp

    app.register_blueprint(forecast_bp)
    client = app.test_client()
    assert client.get("/config?section=unknown").status_code == 404
    assert client.post("/config").status_code == 405
