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
    if section == "forecast":
        assert 'id="config-forecast-workflow"' in page
        stages = [page.index(f"<li>{step}</li>") for step in
                  ("Prepare data", "Train and validate", "Predict and publish")]
        assert stages == sorted(stages)
    else:
        assert f'id="config-{section}"' in page
        assert f'id="config-{section}-title"' in page
        assert f'>{title}</h2>' in page
        assert '<button' not in page
        assert '<form' not in page
        assert '/js/forecast.js' not in page
    for other in {"update", "scheduled"} - {section}:
        assert f'id="config-{other}"' not in page


def test_config_rejects_unknown_sections_and_mutations(app):
    from src.web_app.forecast import forecast_bp

    app.register_blueprint(forecast_bp)
    client = app.test_client()
    assert client.get("/config?section=unknown").status_code == 404
    assert client.post("/config").status_code == 405
