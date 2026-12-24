"""US Housing Price Outlook: a public Streamlit dashboard.

Run locally from the repository root:
    streamlit run dashboard/app.py

It reads the files in published/, or the forecast API when HOUSING_FORECAST_API_URL is set.
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.fresh_code import reload_if_changed

if reload_if_changed():
    st.cache_data.clear()
    st.cache_resource.clear()

from dashboard.api_client import ApiUnavailable, NotAvailable
from dashboard.common import HISTORY_OPTIONS, day_label, fetch, is_overdue, month_label, next_update_due

st.set_page_config(page_title="US Housing Price Outlook", page_icon="🏠", layout="wide")

UNAVAILABLE = "The forecast service is unavailable right now. Please try again shortly."


def sidebar() -> str:
    months = sorted(fetch("forecast_months"), reverse=True)
    if not months:
        raise NotAvailable("No forecasts have been published yet.")
    st.sidebar.header("🏠 Housing Outlook")
    tag = st.sidebar.selectbox(
        "Forecast based on data through",
        months,
        format_func=month_label,
        help="Each month the model is re-run on the newest data. Older forecasts are kept for comparison.",
    )
    window = st.sidebar.radio("History shown", list(HISTORY_OPTIONS), index=1, horizontal=True)
    st.session_state["history_months"] = HISTORY_OPTIONS[window]
    if st.sidebar.button("Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    generated = fetch("national_forecast", months[0])[2].get("generated_at")
    updated = f"Updated {day_label(pd.Timestamp(generated))}. " if generated else ""
    if is_overdue(months[0]):
        st.warning(f"**The latest monthly update is late.** The newest forecast uses data through "
                   f"{month_label(months[0])}, so recent price changes are not included.")
    else:
        updated += f"Next update expected by {day_label(next_update_due(months[0]))}."
    st.sidebar.caption(updated)
    st.sidebar.caption(
        "Median **listing** price (asking price), not sale price. Forecasts are estimates, not financial advice."
    )
    return tag


try:
    st.session_state["tag"] = sidebar()
except ApiUnavailable as exc:
    st.error(f"{UNAVAILABLE}\n\n`{exc}`")
    st.stop()
except NotAvailable as exc:
    st.warning(str(exc))
    st.stop()

page = st.navigation([
    st.Page("views/overview.py", title="Overview", icon="🗺️", default=True),
    st.Page("views/states.py", title="Compare states", icon="📈", url_path="states"),
    st.Page("views/quality.py", title="Model & data quality", icon="🔍", url_path="quality"),
    st.Page("views/about.py", title="About", icon="ℹ️", url_path="about"),
])
try:
    page.run()
except ApiUnavailable as exc:
    st.error(f"{UNAVAILABLE}\n\n`{exc}`")
except NotAvailable as exc:
    st.warning(str(exc))
