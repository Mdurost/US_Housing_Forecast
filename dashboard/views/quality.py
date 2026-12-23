import pandas as pd
import streamlit as st
from dashboard.api_client import NotAvailable
from dashboard.charts import accuracy_by_horizon, accuracy_figure
from dashboard.common import MONEY, backtest_info, fetch, selected_tag

st.title("Model & data quality")
st.caption("How the forecasts are produced and how accurate they have been. Updated every monthly run.")



def show_statistical_method(forecaster: dict, replay: dict, coverage: float | None) -> None:
    labels = {"level_season": "Recent price level + usual seasonal pattern", "seasonal_naive": "Same month last year",
              "persistence": "No change from today"}
    st.subheader("How the forecast is made")
    st.markdown(f"**{forecaster['label']}.** Each month, competing methods are replayed at "
                f"{replay['n_forecast_dates']} past dates ({replay['first_forecast_date']} to "
                f"{replay['last_forecast_date']}), using only the prices known at the time, and the most accurate "
                "is published.")
    c1, c2 = st.columns(2)
    c1.metric("Average error in the replay", f"{replay['mape'][forecaster['id']]:.1f}%",
              help="Average gap between forecast and actual state prices, 1 to 12 months ahead.")
    c2.metric("Actual inside the likely range", f"{coverage:.0%}" if coverage is not None else "n/a",
              help="The aim is at least 80%.")
    st.dataframe(
        pd.DataFrame([
            {"Method": labels.get(k, k), "Average error, states": v, "Average error, US": replay["national_mape"][k]}
            for k, v in sorted(replay["mape"].items(), key=lambda item: item[1])
        ]),
        hide_index=True,
        column_config={c: st.column_config.NumberColumn(format="%.1f%%")
                       for c in ("Average error, states", "Average error, US")},
    )
    st.plotly_chart(accuracy_figure(accuracy_by_horizon(replay)), use_container_width=True, key="replay-horizon")


def show_model_card() -> None:
    st.subheader("Production model")
    try:
        card = fetch("model")
    except NotAvailable:
        st.info("No model card yet.")
        return
    data = card.get("data") or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Model version", f"v{card.get('registered_version') or '—'}")
    c2.metric("Trained on data through", str(data.get("end_date") or "—")[:7])
    c3.metric("Promoted", str(card.get("promoted_at") or "—")[:10])
    evaluation = card.get("evaluation") or {}
    rows = evaluation.get("metrics") or (card.get("holdout") or {}).get("candidate")
    if rows:
        if evaluation:
            st.markdown(
                "**Accuracy on data the model never saw** (lower is better). "
                + evaluation.get("description", "")
                + " The deployed model is then retrained on all data."
            )
        else:
            st.warning("This model predates honest evaluation: its scores below were measured on months it was "
                       "tuned on, so they are optimistic.")
        st.dataframe(
            pd.DataFrame(rows).rename(columns={"model": "Model", "Coverage": "Inside 10–90% range"}),
            hide_index=True,
            column_config={"MAE": MONEY, "RMSE": MONEY,
                           "MAPE": st.column_config.NumberColumn(format="%.2f%%"),
                           "MASE": st.column_config.NumberColumn(format="%.3f"),
                           "Inside 10–90% range": st.column_config.NumberColumn(format="percent")},
        )
        st.caption("MASE compares errors with a 'same month last year' guess: below 1 is better than that guess. "
                   "The baselines are the simple guesses the model must beat.")
    test = (card.get("calibration") or {}).get("test") or {}
    if test:
        st.markdown(
            f"**Likely-range check:** before calibration, {test.get('state_raw', 0):.0%} of actual state prices "
            f"fell inside the model's 10–90% range; after calibration, **{test.get('state_calibrated', 0):.0%}** "
            f"(target 80%)."
        )


_, _, method = fetch("national_forecast", selected_tag())
if backtest_info(method):
    show_statistical_method(method["forecaster"], backtest_info(method),
                            (method.get("interval") or {}).get("tested_coverage_state"))
else:
    show_model_card()

st.subheader("How accurate have past forecasts been?")
try:
    summary = fetch("accuracy")
except NotAvailable:
    summary = None
if not summary or summary.get("status") == "no_data":
    st.info("Not enough time has passed to score past forecasts against actual prices yet.")
else:
    recent = summary.get("recent") or summary.get("overall") or {}
    if str(recent.get("scope", "")).startswith("previous models"):
        st.info("These scores are for an **earlier method that has been replaced**. The current method's own "
                "forecasts can be scored once the months they predict have passed.")
    coverage = recent.get("interval_coverage")
    c1, c2, c3 = st.columns(3)
    c1.metric("Average error", f"{recent.get('mape', 0):.1f}%")
    c2.metric("Actual inside the likely range", f"{coverage:.0%}" if coverage is not None else "—",
              help="The 10-90% range should contain the actual price about 80% of the time.")
    c3.metric("Bias", f"{recent.get('bias_pct', 0):+.1f}%", help="Positive = forecasts were too high.")
    if summary.get("status") == "degraded":
        st.warning("Recent accuracy is below the target thresholds: " + "; ".join(summary.get("alerts", [])))
    by_horizon = accuracy_by_horizon(summary)
    if not by_horizon.empty:
        st.plotly_chart(accuracy_figure(by_horizon), use_container_width=True, key="realized-horizon")
    st.caption(f"Based on {recent.get('n', 0)} state-months with actuals through "
               f"{str(summary.get('actuals_through') or '')[:7]}.")

st.subheader("Latest data checks")
try:
    report = fetch("validation", "latest")
except NotAvailable:
    st.info("No data validation report yet.")
else:
    status = report.get("status", "unknown")
    show = st.success if status == "passed" else st.error
    show(f"Data validation **{status}** for data through {str(report.get('data_end_date') or '')[:7]} "
         f"({report.get('warnings', 0)} warning(s)).")
    checks = pd.DataFrame(report.get("checks") or [])
    if not checks.empty:
        checks["Result"] = [
            "✅ pass" if passed else ("❌ fail" if severity == "error" else "⚠️ warning")
            for passed, severity in zip(checks["passed"], checks["severity"])
        ]
        st.dataframe(checks[["Result", "name", "detail"]].rename(columns={"name": "Check", "detail": "Detail"}),
                     hide_index=True, use_container_width=True)
