import streamlit as st
from dashboard.charts import (
    change_map,
    change_phrase,
    forecast_figure,
    method_labels,
    methods_figure,
    methods_table,
    outlook,
    seasonal_phrase,
    state_name,
    state_outlook_table,
)
from dashboard.common import (
    DEFAULT_STATES,
    MONEY,
    PERCENT,
    PERCENT_CHANGE,
    fetch,
    fetch_comparison,
    fetch_history,
    missing_history_note,
    money,
    money_short,
    month_label,
    national_label,
    range_note,
    selected_tag,
    typical_error,
)

tag = selected_tag()
forecast, _model, method = fetch("national_forecast", tag)
history = fetch_history("national_history", tag)
st.title("US housing price outlook")
st.caption(f"Forecast based on Realtor.com data through **{month_label(tag)}** · {national_label(method)}")

forecaster = (method.get("forecaster") or {}).get("id")
_, _, latest_method = fetch("national_forecast", "latest")
if forecaster != (latest_method.get("forecaster") or {}).get("id"):
    st.warning("This older forecast was made with a method that has since been replaced by a more accurate one. "
               "Choose the newest month in the sidebar for the current outlook.")

# ---------------------------------------------------------------- headline numbers
final = forecast.sort_values("date").iloc[-1]
c1, c2, c3 = st.columns(3)
if history is not None:
    o = outlook(history, forecast)
    c1.metric(f"Typical listing price ({o['current_date']:%b %Y})", money(o["current"]))
    c2.metric(f"Expected by {o['forecast_date']:%b %Y}", money(o["forecast"]), f"{o['change_pct']:+.1f}%",
              delta_color="inverse")
    summary = (f"Typical US listing prices are expected to "
               f"{change_phrase(o['change_pct'], format(o['forecast_date'], '%B %Y'))}. ")
else:
    first = forecast.sort_values("date").iloc[0]
    c1.metric(f"Forecast for {first['date']:%b %Y}", money(first["median_forecast"]))
    c2.metric(f"Expected by {final['date']:%b %Y}", money(final["median_forecast"]))
    summary = f"Typical US listing prices are expected to be about **{money(final['median_forecast'])}** " \
              f"by {final['date']:%B %Y}. "
c3.metric("Likely range (10%–90%)", f"{money_short(final['q10'])} – {money_short(final['q90'])}",
          help=f"{money(final['q10'])} to {money(final['q90'])}")
st.info(summary + seasonal_phrase(forecast) + f"The likely range for {final['date']:%B %Y} is **{money(final['q10'])}** to "
        f"**{money(final['q90'])}**.")
st.caption(range_note(method))

# ------------------------------------------------------- national history + forecast
st.subheader("Price history and 12-month forecast")
st.plotly_chart(forecast_figure(history, forecast, "Typical US listing price: actual and forecast"),
                use_container_width=True, key="national-chart")
if history is None:
    missing_history_note()

# ------------------------------------------------------------- single state lookup
st.subheader("Look up a state")
state_forecasts = fetch("state_forecasts", tag)
state_history = fetch_history("state_history", tag)
states = sorted(state_forecasts["state"].unique(), key=state_name)
default = next((s for s in DEFAULT_STATES if s in states), states[0])
state = st.selectbox("State", states, index=states.index(default), format_func=state_name, key="overview-state")
one_history = state_history[state_history["state"] == state] if state_history is not None else None
one_forecast = state_forecasts[state_forecasts["state"] == state]
st.plotly_chart(forecast_figure(one_history, one_forecast, f"{state_name(state)}: actual and forecast"),
                use_container_width=True, key="state-chart")


# --------------------------------------------------------------- other methods
def show_other_methods(others, tests, recipes) -> None:
    st.subheader("What do other methods say?")
    st.markdown("Two other methods are being tested alongside the published forecast. A wide gap between them means the "
                "outlook is less certain. A small gap proves little, because each is averaged with the published forecast.")
    area = st.selectbox("Area", ["us", *states], format_func=lambda s: "United States" if s == "us" else state_name(s),
                        key="methods-area")
    if area == "us":
        area_history, published = history, forecast
    else:
        area_history = state_history[state_history["state"] == area] if state_history is not None else None
        published = state_forecasts[state_forecasts["state"] == area]
    others = others[others["state"] == area]
    name = "United States" if area == "us" else state_name(area)
    published_id = forecaster or "level_season"
    labels = method_labels(others, recipes, published_id)
    st.plotly_chart(methods_figure(area_history, published, others, labels, f"{name}: three forecasts compared"),
                    use_container_width=True, key="methods-chart")

    has_history = area_history is not None and not area_history.empty
    current = float(area_history.sort_values("date")["median_listing_price"].iloc[-1]) if has_history else None
    comparison = methods_table(published, others, tests, labels, published_id, area, current)
    low, high = comparison["Forecast"].min(), comparison["Forecast"].max()
    st.markdown(f"For {published['date'].max():%B %Y} the methods range from **{money(low)}** to **{money(high)}**.")
    errors = [c for c in comparison if c.startswith("Error")]
    st.dataframe(comparison, hide_index=True, use_container_width=True,
                 column_config={"Forecast": MONEY, "Change %": PERCENT_CHANGE, **dict.fromkeys(errors, PERCENT)})
    st.caption(f"Errors are how far off each method was, on average, when replayed at past dates "
               f"({'US price' if area == 'us' else 'average of all states'}, 1 to 12 months ahead). "
               "*Recent growth, fading out* assumes last year's price growth continues but slows down. *Machine learning* "
               "also looks at homes for sale, mortgage rates, unemployment and other data. Both are still on trial, so the "
               "published forecast remains the main one.")


comparison_data = fetch_comparison(tag)
if comparison_data is not None:
    show_other_methods(*comparison_data)

# ------------------------------------------------------------------- map + tables
if state_history is None:
    missing_history_note()
    st.stop()
st.subheader("Where are prices heading?")
table = state_outlook_table(state_history, state_forecasts)
st.plotly_chart(change_map(table), use_container_width=True, key="change-map")
error = typical_error(method)
if error is not None:
    st.caption(f"A state's price 12 months ahead has typically been off by about **{error:.1f}%**. Treat a smaller "
               f"expected change than that as \"no clear change\".")

columns = ["State", "Current median", "Forecast median", "Change %"]
config = {"Current median": MONEY, "Forecast median": MONEY, "Change %": PERCENT_CHANGE}
rising, falling = st.columns(2)
rising.markdown("**Biggest expected increases**")
rising.dataframe(table.head(5)[columns], hide_index=True, column_config=config, use_container_width=True)
falling.markdown("**Biggest expected decreases**")
falling.dataframe(table.tail(5).iloc[::-1][columns], hide_index=True, column_config=config, use_container_width=True)
