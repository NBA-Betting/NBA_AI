"""Forecast UI; the application registers the page and job API separately."""

from flask import Blueprint, current_app, render_template


forecast_bp = Blueprint("forecast", __name__, template_folder="templates")


@forecast_bp.app_context_processor
def forecast_navigation():
    return {"forecast_page_registered": "forecast.forecast_page" in current_app.view_functions}


@forecast_bp.get("/forecast")
def forecast_page():
    return render_template("forecast.html")
