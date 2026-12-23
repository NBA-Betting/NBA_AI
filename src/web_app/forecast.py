"""Config and legacy Forecast pages; the job API is registered separately."""

from flask import Blueprint, abort, current_app, render_template, request


forecast_bp = Blueprint("forecast", __name__, template_folder="templates")

CONFIG_SECTIONS = (
    ("update", "Update Data"),
    ("scheduled", "Scheduled"),
    ("forecast", "Forecast"),
)


@forecast_bp.app_context_processor
def config_navigation():
    return {"config_page_registered": "forecast.config_page" in current_app.view_functions}


@forecast_bp.get("/config")
def config_page():
    section = request.args.get("section", "update")
    if not any(key == section for key, _ in CONFIG_SECTIONS):
        abort(404)
    return render_template("config.html", section=section, sections=CONFIG_SECTIONS)


@forecast_bp.get("/forecast")
def forecast_page():
    return render_template("forecast.html")
