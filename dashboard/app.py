"""US Housing Price Outlook: a Streamlit dashboard on top of the forecast API.

Run locally from the repository root:
    streamlit run dashboard/app.py      # API at HOUSING_FORECAST_API_URL (default http://localhost:8000)
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dashboard.api_client import ApiUnavailable, NotAvailable
from dashboard.common import HISTORY_OPTIONS, fetch, month_label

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
