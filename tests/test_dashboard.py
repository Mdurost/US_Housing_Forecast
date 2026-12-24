import datetime as dt
import json
import socket
import threading
import time

import httpx
import pandas as pd
import pytest
import streamlit as st
from dashboard.api_client import ApiUnavailable, ForecastApiClient, NotAvailable
from dashboard.charts import (
    accuracy_by_horizon,
    change_map,
    change_phrase,
    comparison_figure,
    forecast_figure,
    method_labels,
    methods_figure,
    methods_table,
    outlook,
    seasonal_phrase,
    state_name,
    state_outlook_table,
)
from dashboard.common import is_overdue, next_update_due
from dashboard.file_client import FileForecastClient
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from housing_forecast.api import create_app
from housing_forecast.api.settings import ApiSettings


# ------------------------------------------------------------------ client
@pytest.fixture
def api(outputs):
    client = TestClient(create_app(outputs, ApiSettings(rate_limit=None)))
    yield ForecastApiClient("http://unused", http=client)
    client.close()


def test_client_reads_forecasts_and_history(api):
    assert api.forecast_months() == ["2026-06", "2026-07"]
    national, model, method = api.national_forecast("latest")
    assert pd.api.types.is_datetime64_any_dtype(national["date"]) and model["registered_version"] == "3"
    assert method == {}  # fixture metadata predates method info
    states = api.state_forecasts("2026-07", ["ca"])
    assert set(states["state"]) == {"ca"}
    history = api.state_history("2026-07", 12, ["tx"])
    assert len(history) == 12 and set(history["state"]) == {"tx"}
    assert len(api.national_history("2026-07", 24)) == 24
    assert api.accuracy()["status"] == "ok"
    assert api.validation()["status"] == "failed"


def test_client_maps_errors(api):
    with pytest.raises(NotAvailable, match="re-run predict"):
        api.state_history("2026-06")

    def refuse(request):
        raise httpx.ConnectError("refused", request=request)

    down = ForecastApiClient("http://x", http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(refuse)))
    with pytest.raises(ApiUnavailable, match="Cannot reach"):
        down.forecast_months()
    for code in (429, 500):
        broken = ForecastApiClient(
            "http://x",
            http=httpx.Client(base_url="http://x", transport=httpx.MockTransport(lambda r, c=code: httpx.Response(c))),
        )
        with pytest.raises(ApiUnavailable):
            broken.forecast_months()


# ------------------------------------------------------------------ charts
@pytest.fixture
def series():
    dates = pd.date_range("2025-01-01", periods=6, freq="MS")
    history = pd.DataFrame({"state": ["ca"] * 6 + ["tx"] * 6, "date": list(dates) * 2,
                            "median_listing_price": [100.0] * 6 + [200.0] * 6})
    future = pd.date_range("2025-07-01", periods=3, freq="MS")
    forecasts = pd.DataFrame({"state": ["ca"] * 3 + ["tx"] * 3, "date": list(future) * 2,
                              "q10": [95, 98, 100, 180, 175, 170], "median_forecast": [101, 105, 110, 198, 195, 190],
                              "q90": [107, 112, 120, 215, 214, 212]})
    return history, forecasts


def test_outlook_and_state_table(series):
    history, forecasts = series
    o = outlook(history[history.state == "ca"], forecasts[forecasts.state == "ca"])
    assert o["current"] == 100 and o["forecast"] == 110 and o["low"] == 100 and o["high"] == 120
    assert o["change_pct"] == pytest.approx(10.0)
    table = state_outlook_table(history, forecasts)
    assert table["state"].tolist() == ["ca", "tx"]  # sorted by expected change, descending
    assert table.loc[1, "Change %"] == pytest.approx(-5.0)
    assert table.loc[0, "State"] == "California" and state_name("zz") == "ZZ"


def test_small_changes_are_not_called_a_rise_or_fall():
    assert "about the same" in change_phrase(0.4, "May 2027") and "about the same" in change_phrase(-0.9, "May 2027")
    assert "rise about 2.5%" in change_phrase(2.5, "May 2027") and "fall about 3.0%" in change_phrase(-3.0, "May 2027")
    dates = pd.to_datetime(["2026-12-01", "2027-06-01"])
    text = seasonal_phrase(pd.DataFrame({"date": dates, "median_forecast": [100.0, 107.0]}))
    assert "lowest around **December 2026**" in text and "highest around **June 2027**" in text and "7%" in text
    assert seasonal_phrase(pd.DataFrame({"date": dates, "median_forecast": [100.0, 101.0]})) == ""


def test_figures_build(series):
    history, forecasts = series
    fig = forecast_figure(history[history.state == "ca"], forecasts[forecasts.state == "ca"], "CA")
    assert [t.name for t in fig.data][1:] == ["Likely range (10-90%)", "Actual", "Forecast"]
    forecast_trace = fig.data[3]
    assert list(forecast_trace.y) == [100.0, 101, 105, 110]  # joined to the last actual value
    assert len(comparison_figure(history, forecasts).data) == 4
    choropleth = change_map(state_outlook_table(history, forecasts))
    assert list(choropleth.data[0].locations) == ["CA", "TX"]


def test_figures_without_history(series):
    _, forecasts = series
    for missing in (None, pd.DataFrame()):
        fig = forecast_figure(missing, forecasts[forecasts.state == "ca"], "CA")
        assert [t.name for t in fig.data][1:] == ["Likely range (10-90%)", "Forecast"]
        assert list(fig.data[2].y) == [101, 105, 110]
    comparison = comparison_figure(None, forecasts)
    assert [t.name for t in comparison.data] == ["California forecast", "Texas forecast"]


def test_other_methods_are_compared_with_the_published_forecast(series):
    history, forecasts = series
    history, published = history[history.state == "ca"], forecasts[forecasts.state == "ca"]
    others = pd.DataFrame({"method": ["fading_trend_average"] * 3 + ["brand_new"] * 3, "state": "ca",
                           "date": list(published["date"]) * 2, "forecast": [102, 107, 115, 99, 98, 97]})
    labels = method_labels(others, {}, "level_season")
    fig = methods_figure(history, published, others, labels, "CA")
    assert [t.name for t in fig.data][3:] == ["Published forecast", "Recent growth, fading out", "Brand new"]
    assert list(fig.data[4].y) == [100.0, 102, 107, 115]

    tests = pd.DataFrame({"period": ["Recent", "Recent"], "method": ["level_season", "fading_trend_average"],
                          "state_error": [2.0, 1.9], "us_error": [0.9, 1.0]})
    table = methods_table(published, others, tests, labels, "level_season", "ca", 100.0).set_index("Method")
    assert table["Change %"].tolist() == pytest.approx([10.0, 15.0, -3.0])
    assert table.loc["Published forecast", "Error, last 3 years"] == 2.0
    assert pd.isna(table.loc["Brand new", "Error, last 3 years"])  # an untested method still shows


def test_machine_learning_label_says_what_it_is_averaged_from():
    others = pd.DataFrame({"method": ["fading_trend_average", "light_gbm_all_average"]})
    labels = method_labels(others, {}, "level_season")  # saved before recipes were
    assert list(labels.values()) == ["Recent growth, fading out", "Machine learning (50% published + 50% LightGBM)"]
    saved = {"light_gbm_all_average": {"parts": [
        {"id": "level_season", "weight": 0.75}, {"id": "new", "weight": 0.25, "algorithm": "NewML"}]}}
    assert method_labels(others, saved, "level_season")["light_gbm_all_average"] == \
        "Machine learning (75% published + 25% NewML)"
    # Another method was published that month, so the other part isn't the published forecast.
    assert "(75% level season + 25% NewML)" in method_labels(others, saved, "seasonal_naive")["light_gbm_all_average"]


def test_accuracy_by_horizon():
    table = accuracy_by_horizon({"by_horizon": {"2": {"n": 5, "mape": 3.0}, "1": {"n": 5, "mape": 2.0}}})
    assert table["Months ahead"].tolist() == [1, 2] and table["MAPE %"].tolist() == [2.0, 3.0]
    assert accuracy_by_horizon({}).empty


# ------------------------------------------------------------------ app (end to end)
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def live_api(outputs, monkeypatch):
    import uvicorn

    port = _free_port()
    server = uvicorn.Server(uvicorn.Config(create_app(outputs, ApiSettings()), host="127.0.0.1", port=port,
                                          log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.time() + 10
    while not server.started and time.time() < deadline:
        time.sleep(0.05)
    monkeypatch.setenv("HOUSING_FORECAST_API_URL", f"http://127.0.0.1:{port}")
    monkeypatch.setattr("dashboard.common.today", lambda: dt.date(2026, 8, 25))
    st.cache_data.clear()
    st.cache_resource.clear()
    yield
    server.should_exit = True
    thread.join(timeout=5)
    st.cache_data.clear()
    st.cache_resource.clear()


def _app() -> AppTest:
    return AppTest.from_file("../dashboard/app.py", default_timeout=60)


def _charts(at: AppTest) -> list:
    return list(at.get("plotly_chart"))


def test_dashboard_pages_render(live_api):
    at = _app().run()
    assert not at.exception, at.exception
    assert at.title[0].value == "US housing price outlook"
    labels = [m.label for m in at.metric]
    assert labels[0] == "Typical listing price (Jul 2026)" and labels[2] == "Likely range (10%\u201390%)"
    assert any("not** been checked" in c.value for c in at.caption)  # uncalibrated forecast is flagged
    assert not any("%?" in c.value for c in at.caption)
    assert at.metric[0].value == "$2"  # mean of the fixture's CA and TX history
    assert at.sidebar.selectbox[0].value == "2026-07"
    assert "expected to" in at.info[0].value
    # National history+forecast chart, single-state lookup chart, method comparison, and the change map.
    assert len(_charts(at)) == 4
    assert [s.value for s in at.subheader][:2] == ["Price history and 12-month forecast", "Look up a state"]
    assert at.selectbox(key="overview-state").value == "ca"
    methods = next(d.value for d in at.dataframe if "Method" in d.value)
    assert methods["Method"].tolist() == ["Published forecast", "Recent growth, fading out",
                                          "Machine learning (75% published + 25% LightGBM)"]  # as saved in the fixture
    assert methods["Forecast"].tolist() == pytest.approx([3.5, 3.6, 3.7]) and methods["Error, last 3 years"].eq(1).all()
    at.selectbox(key="methods-area").set_value("tx").run()
    methods = next(d.value for d in at.dataframe if "Method" in d.value)
    assert methods["Forecast"].tolist() == pytest.approx([4.5, 4.6, 4.7]) and methods["Error, last 3 years"].eq(2).all()

    at.switch_page("views/states.py").run()
    assert not at.exception, at.exception
    assert at.title[0].value == "Compare states"
    assert at.multiselect[0].value == ["ca", "tx"]
    # Side-by-side comparison plus one history+forecast chart per selected state.
    assert len(_charts(at)) == 3
    at.multiselect[0].set_value(["tx"]).run()
    assert not at.exception and len(_charts(at)) == 2

    at.switch_page("views/quality.py").run()
    assert not at.exception, at.exception
    assert [m.label for m in at.metric][:3] == ["Model version", "Trained on data through", "Promoted"]
    assert at.metric[0].value == "v3"
    assert any("Data validation **failed**" in e.value for e in at.error)

    at.switch_page("views/about.py").run()
    assert not at.exception and at.title[0].value == "About these forecasts"


def test_statistical_forecast_is_described_as_such(outputs, live_api):
    path = outputs.resolve(outputs.paths.output_dir) / "forecasts" / "forecast_metadata_2026-07.json"
    methods = {"level_season": 3.0, "seasonal_naive": 4.0, "persistence": 4.3}
    path.write_text(json.dumps({
        "forecast_month": "2026-07", "generated_at": "2026-08-15T06:00:00Z", "model": {},
        "forecaster": {"kind": "statistical", "id": "level_season", "label": "Recent price level", "backtest": {
            "n_forecast_dates": 36, "first_forecast_date": "2023-07", "last_forecast_date": "2026-06",
            "mape": methods, "national_mape": methods, "by_horizon": {"2": {"n": 9, "mape": 3.5}},
        }},
        "interval": {"calibrated": True, "tested_coverage_state": 0.91},
    }))
    at = _app().run()
    assert not at.exception, at.exception
    assert any("36 past monthly dates" in c.value and "91%" in c.value for c in at.caption)
    assert any("off by about **3.5%**" in c.value for c in at.caption)
    assert not at.warning
    at.sidebar.selectbox[0].select("2026-06").run()  # made before the current method
    assert any("since been replaced" in w.value for w in at.warning)
    at.sidebar.selectbox[0].select("2026-07").run()
    at.switch_page("views/quality.py").run()
    assert not at.exception, at.exception
    assert at.metric[0].label == "Average error in the replay" and at.metric[0].value == "3.0%"
    assert "Model version" not in [m.label for m in at.metric]


def test_file_client_matches_the_api(api, outputs):
    files = FileForecastClient(str(outputs.resolve(outputs.paths.output_dir)))
    assert files.forecast_months() == api.forecast_months()
    for tag in ("latest", "2026-07"):
        ours, theirs = files.national_forecast(tag), api.national_forecast(tag)
        pd.testing.assert_frame_equal(ours[0], theirs[0], check_dtype=False)
        assert ours[1:] == theirs[1:]
        for method in ("state_forecasts", "national_history", "state_history"):
            pd.testing.assert_frame_equal(
                getattr(files, method)(tag).reset_index(drop=True), getattr(api, method)(tag), check_dtype=False
            )
        ours, theirs = files.comparison(tag), api.comparison(tag)
        for i in range(2):
            pd.testing.assert_frame_equal(ours[i], theirs[i], check_dtype=False)
        assert ours[2] == theirs[2] and ours[2]["light_gbm_all_average"]["parts"][1]["weight"] == 0.25
    for client in (files, api):
        with pytest.raises(NotAvailable):
            client.comparison("2026-06")
    assert files.validation() == api.validation() and files.accuracy() == api.accuracy()
    with pytest.raises(NotAvailable, match="re-run predict"):
        files.state_history("2026-06")
    with pytest.raises(NotAvailable):
        files.national_forecast("1999-01")


def test_dashboard_runs_from_files_and_flags_late_updates(outputs, monkeypatch):
    monkeypatch.delenv("HOUSING_FORECAST_API_URL", raising=False)
    monkeypatch.setenv("HOUSING_FORECAST_DATA_DIR", str(outputs.resolve(outputs.paths.output_dir)))
    monkeypatch.setattr("dashboard.common.today", lambda: dt.date(2026, 9, 20))
    st.cache_data.clear()
    st.cache_resource.clear()
    at = _app().run()
    assert not at.exception, at.exception
    assert not at.warning and len(_charts(at)) == 4
    assert any("Next update expected by September 20, 2026" in c.value for c in at.sidebar.caption)
    monkeypatch.setattr("dashboard.common.today", lambda: dt.date(2026, 9, 21))
    at.run()
    assert "update is late" in at.warning[0].value and "July 2026" in at.warning[0].value
    st.cache_data.clear()
    st.cache_resource.clear()


def test_unknown_us_price_measure_is_an_error_not_a_wrong_chart(api, outputs, monkeypatch):
    """Outdated code reading newer files must not chart history and forecast on different measures."""
    directory = outputs.resolve(outputs.paths.output_dir)
    metadata = directory / "forecasts" / "forecast_metadata_2026-07.json"
    metadata.write_text(json.dumps({"forecast_month": "2026-07", "model": {}, "national_weighting": "future"}))
    for client in (api, FileForecastClient(str(directory))):
        with pytest.raises(ApiUnavailable, match="unknown US price measure 'future'"):
            client.national_history("2026-07")

    monkeypatch.delenv("HOUSING_FORECAST_API_URL", raising=False)
    monkeypatch.setenv("HOUSING_FORECAST_DATA_DIR", str(directory))
    monkeypatch.setattr("dashboard.common.today", lambda: dt.date(2026, 8, 25))
    st.cache_data.clear()
    st.cache_resource.clear()
    at = _app().run()
    assert not at.exception, at.exception
    assert "restart it" in at.error[0].value and not _charts(at)
    st.cache_data.clear()
    st.cache_resource.clear()


def test_next_update_due_crosses_the_year_end(monkeypatch):
    assert next_update_due("2026-11") == dt.date(2027, 1, 20)
    monkeypatch.setattr("dashboard.common.today", lambda: dt.date(2026, 12, 31))
    assert not is_overdue("2026-11") and is_overdue("2026-10")


def test_history_window_selector(live_api):
    at = _app().run()
    assert at.sidebar.radio[0].value == "5 years"
    at.sidebar.radio[0].set_value("2 years").run()
    assert not at.exception, at.exception
    assert at.session_state["history_months"] == 24
    at.sidebar.radio[0].set_value("All (since 2018)").run()
    assert not at.exception and at.session_state["history_months"] == 600
    assert len(_charts(at)) == 4


def test_dashboard_older_forecast_without_history(live_api):
    """Forecasts saved before history was recorded still get charts (forecast only) instead of tables."""
    at = _app().run()
    at.sidebar.selectbox[0].select("2026-06").run()
    assert not at.exception, at.exception
    assert len(_charts(at)) == 2  # national + state lookup; no comparison was saved, and the map needs history
    assert any("only the forecast is charted" in c.value for c in at.caption)
    assert at.metric[0].label == "Forecast for Aug 2026"

    at.switch_page("views/states.py").run()
    assert not at.exception, at.exception
    assert len(_charts(at)) == 3  # comparison + one per state, forecast only


def test_dashboard_api_down(monkeypatch):
    monkeypatch.setenv("HOUSING_FORECAST_API_URL", f"http://127.0.0.1:{_free_port()}")
    st.cache_data.clear()
    st.cache_resource.clear()
    at = _app().run()
    assert not at.exception
    assert "unavailable" in at.error[0].value
    st.cache_resource.clear()
