"""Shared helpers for dashboard pages: cached API access and formatting."""

from __future__ import annotations

import datetime as dt
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from dashboard.api_client import ForecastApiClient

HISTORY_MONTHS = 60
HISTORY_OPTIONS = {"2 years": 24, "5 years": 60, "All (since 2018)": 600}
DEFAULT_STATES = ["ca", "tx", "fl"]

# A month's data is normally out, and the forecast updated, by this day of the following month.
UPDATE_DUE_DAY = 20


def source() -> str:
    """Where forecasts come from: an API address if configured, otherwise the published files."""
    default = os.environ.get("HOUSING_FORECAST_DATA_DIR") or str(Path(__file__).resolve().parents[1] / "published")
    return os.environ.get("HOUSING_FORECAST_API_URL") or default


def today() -> dt.date:
    return dt.datetime.now(dt.timezone.utc).date()


def next_update_due(tag: str) -> dt.date:
    """When the forecast after the one based on data through ``tag`` should be available."""
    return (pd.Timestamp(tag + "-01") + pd.DateOffset(months=2, days=UPDATE_DUE_DAY - 1)).date()


def is_overdue(tag: str) -> bool:
    return today() > next_update_due(tag)


def day_label(day: dt.date) -> str:
    return f"{day:%B} {day.day}, {day.year}"


def cache_ttl() -> int:
    return int(os.environ.get("DASHBOARD_CACHE_TTL", "300"))


@st.cache_resource
def _client(location: str):
    if location.startswith(("http://", "https://")):
        return ForecastApiClient(location)
    from dashboard.file_client import FileForecastClient

    return FileForecastClient(location)


@st.cache_data(ttl=cache_ttl(), show_spinner=False)
def _fetch(location: str, method: str, *args):
    return getattr(_client(location), method)(*args)


def fetch(method: str, *args):
    """Call a ForecastApiClient method; results are cached per source for DASHBOARD_CACHE_TTL seconds."""
    return _fetch(source(), method, *args)


def money(value: float) -> str:
    return f"${value:,.0f}"


def money_short(value: float) -> str:
    """Compact dollars for tight spaces, e.g. $417k or $1.25M."""
    if abs(value) >= 1_000_000:
        return f"${value / 1_000_000:,.2f}M"
    if abs(value) >= 1_000:
        return f"${value / 1_000:,.0f}k"
    return f"${value:,.0f}"


def month_label(tag: str) -> str:
    return pd.Timestamp(tag + "-01").strftime("%B %Y")


def selected_tag() -> str:
    return st.session_state["tag"]


def history_months() -> int:
    return st.session_state.get("history_months", HISTORY_MONTHS)


def fetch_history(method: str, tag: str):
    """History for the selected window, or None when the forecast was saved without history."""
    from dashboard.api_client import NotAvailable

    try:
        return fetch(method, tag, history_months())
    except NotAvailable:
        return None


def fetch_comparison(tag: str):
    """Other methods' forecasts, past errors and make-up, or None when they weren't saved with this forecast."""
    from dashboard.api_client import NotAvailable

    try:
        return fetch("comparison", tag)
    except NotAvailable:
        return None


def missing_history_note() -> None:
    st.caption("ℹ️ Actual price history wasn't saved with this forecast month, so only the forecast is charted. "
               "It is added automatically on the next pipeline run.")


def national_label(method: dict) -> str:
    if method.get("national_weighting") == "official":
        return "US figure = Realtor.com's national median"
    if method.get("national_weighting") == "listings":
        return "US figure = states weighted by their number of active listings"
    return "US figure = simple average of the 50 states + DC"


def backtest_info(method: dict) -> dict:
    """Replay of the published method over past forecast dates (empty for trained models)."""
    return (method.get("forecaster") or {}).get("backtest") or {}


def typical_error(method: dict) -> float | None:
    """Average % error for a state's price at the longest horizon, from the replay."""
    by_horizon = backtest_info(method).get("by_horizon") or {}
    return by_horizon[max(by_horizon, key=int)]["mape"] if by_horizon else None


def range_note(method: dict) -> str:
    """Plain-language description of the 10-90% range, honest about how well it has held up."""
    interval = method.get("interval") or {}
    tested = interval.get("tested_coverage_state")
    replay = backtest_info(method)
    if replay and tested is not None:
        return (f"The shaded range is based on how far off this method has really been. Replaying it at "
                f"{replay['n_forecast_dates']} past monthly dates, **{tested:.0%}** of actual state prices fell inside "
                f"the range (the aim is at least 80%).")
    if interval.get("calibrated") and tested is not None:
        return (f"The shaded range is the model's 10%–90% range, adjusted so it held up in testing: on the most "
                f"recent 12 months (data the model never saw), **{tested:.0%}** of actual state prices fell inside "
                f"it (target 80%).")
    return ("The shaded range is the model's raw 10%–90% range. It has **not** been checked against real outcomes "
            "for this forecast, and earlier ranges proved too narrow, so treat it as a minimum spread.")


MONEY = st.column_config.NumberColumn(format="$%,.0f")
PERCENT_CHANGE = st.column_config.NumberColumn(format="%+.1f%%")
PERCENT = st.column_config.NumberColumn(format="%.1f%%")
