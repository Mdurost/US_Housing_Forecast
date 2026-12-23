import streamlit as st
from dashboard.charts import comparison_figure, forecast_figure, outlook, state_name, state_outlook_table
from dashboard.common import (
    DEFAULT_STATES,
    MONEY,
    PERCENT_CHANGE,
    fetch,
    fetch_history,
    missing_history_note,
    money,
    selected_tag,
)

tag = selected_tag()
st.title("Compare states")
forecasts = fetch("state_forecasts", tag)
history = fetch_history("state_history", tag)
available = sorted(forecasts["state"].unique(), key=state_name)
defaults = [s for s in DEFAULT_STATES if s in available] or available[:3]
selected = st.multiselect("States", available, default=defaults, format_func=state_name, max_selections=8)

if not selected:
    st.info("Choose one or more states to compare.")
else:
    chosen_history = history[history["state"].isin(selected)] if history is not None else None
    chosen = forecasts[forecasts["state"].isin(selected)]
    st.subheader("Price history and forecast, side by side")
    st.caption("Solid lines are actual prices; dashed lines are the 12-month forecasts.")
    st.plotly_chart(comparison_figure(chosen_history, chosen), use_container_width=True, key="comparison")
    if history is None:
        missing_history_note()

    st.subheader("Each state with its likely range")
    st.caption("Blue = actual price · orange dashed = forecast · shaded = likely range (10–90%).")
    columns = st.columns(2)
    for i, state in enumerate(selected):
        state_history = history[history["state"] == state] if history is not None else None
        state_forecast = forecasts[forecasts["state"] == state]
        final = state_forecast.sort_values("date").iloc[-1]
        if state_history is not None and not state_history.empty:
            o = outlook(state_history, state_forecast)
            title = f"{state_name(state)}: {money(o['current'])} → {money(o['forecast'])} ({o['change_pct']:+.1f}%)"
        else:
            title = f"{state_name(state)}: {money(final['median_forecast'])} by {final['date']:%b %Y}"
        figure = forecast_figure(state_history, state_forecast, title)
        figure.update_layout(height=340, title={"font": {"size": 14}}, showlegend=False)
        columns[i % 2].plotly_chart(figure, use_container_width=True, key=f"chart-{state}")

if history is not None:
    st.subheader("All states")
    table = state_outlook_table(history, forecasts)
    st.dataframe(
        table.drop(columns="state"),
        hide_index=True,
        use_container_width=True,
        column_config={**{c: MONEY for c in ("Current median", "Forecast median", "Low (10%)", "High (90%)")},
                       "Change %": PERCENT_CHANGE},
    )
st.download_button("Download state forecasts (CSV)", forecasts.to_csv(index=False).encode(),
                   file_name=f"state_forecast_{tag}.csv", mime="text/csv")
