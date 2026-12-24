"""Pure data shaping and Plotly figures for the dashboard (no Streamlit imports, so they are unit-testable)."""

from __future__ import annotations

from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

STATE_NAMES = {
    "al": "Alabama", "ak": "Alaska", "az": "Arizona", "ar": "Arkansas", "ca": "California", "co": "Colorado",
    "ct": "Connecticut", "de": "Delaware", "dc": "District of Columbia", "fl": "Florida", "ga": "Georgia",
    "hi": "Hawaii", "id": "Idaho", "il": "Illinois", "in": "Indiana", "ia": "Iowa", "ks": "Kansas",
    "ky": "Kentucky", "la": "Louisiana", "me": "Maine", "md": "Maryland", "ma": "Massachusetts", "mi": "Michigan",
    "mn": "Minnesota", "ms": "Mississippi", "mo": "Missouri", "mt": "Montana", "ne": "Nebraska", "nv": "Nevada",
    "nh": "New Hampshire", "nj": "New Jersey", "nm": "New Mexico", "ny": "New York", "nc": "North Carolina",
    "nd": "North Dakota", "oh": "Ohio", "ok": "Oklahoma", "or": "Oregon", "pa": "Pennsylvania", "ri": "Rhode Island",
    "sc": "South Carolina", "sd": "South Dakota", "tn": "Tennessee", "tx": "Texas", "ut": "Utah", "vt": "Vermont",
    "va": "Virginia", "wa": "Washington", "wv": "West Virginia", "wi": "Wisconsin", "wy": "Wyoming",
}
HISTORY_COLOR = "#2b6cb0"
FORECAST_COLOR = "#dd6b20"
BAND_COLOR = "rgba(221, 107, 32, 0.18)"
OTHER_COLORS = ["#6b46c1", "#2f855a", "#b83280"]
# Methods run alongside the published one (experiments/shadow.py).
METHOD_NAMES = {"fading_trend_average": "Recent growth, fading out", "light_gbm_all_average": "Machine learning"}
# What machine-learning methods were made of in months saved before experiments/shadow.py recorded it.
UNRECORDED_METHODS = {"light_gbm_all_average": {"parts": [
    {"id": "level_season", "weight": 0.5}, {"id": "light_gbm_all", "weight": 0.5, "algorithm": "LightGBM"},
]}}


def state_name(code: str) -> str:
    return STATE_NAMES.get(code.lower(), code.upper())


def outlook(history: pd.DataFrame, forecast: pd.DataFrame) -> dict[str, float | pd.Timestamp]:
    """Latest observed price vs the final forecast month (median and 10-90% range)."""
    current = history.sort_values("date").iloc[-1]
    final = forecast.sort_values("date").iloc[-1]
    price = float(current["median_listing_price"])
    return {
        "current_date": current["date"],
        "current": price,
        "forecast_date": final["date"],
        "forecast": float(final["median_forecast"]),
        "low": float(final["q10"]),
        "high": float(final["q90"]),
        "change_pct": (float(final["median_forecast"]) / price - 1) * 100,
    }


def change_phrase(change_pct: float, by: str) -> str:
    """Plain-language 12-month change; moves under 1% are far smaller than the forecast's own error."""
    if abs(change_pct) < 1:
        return f"stay **about the same** through {by} ({change_pct:+.1f}%)"
    return f"**{'rise' if change_pct > 0 else 'fall'} about {abs(change_pct):.1f}%** by {by}"


def seasonal_phrase(forecast: pd.DataFrame) -> str:
    """When the forecast is highest and lowest, if the difference is big enough to matter to a buyer."""
    high = forecast.loc[forecast["median_forecast"].idxmax()]
    low = forecast.loc[forecast["median_forecast"].idxmin()]
    gap = (high["median_forecast"] / low["median_forecast"] - 1) * 100
    if gap < 2:
        return ""
    return (f"Within the year, asking prices are expected to be lowest around **{low['date']:%B %Y}** and highest "
            f"around **{high['date']:%B %Y}**, about {gap:.0f}% apart. ")


def state_outlook_table(history: pd.DataFrame, forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row per state: current price, 12-month forecast, range, and % change. Sorted by change."""
    rows = []
    for state, forecast in forecasts.groupby("state"):
        state_history = history[history["state"] == state]
        if state_history.empty:
            continue
        o = outlook(state_history, forecast)
        rows.append({
            "state": state,
            "State": state_name(state),
            "Current median": o["current"],
            "Forecast median": o["forecast"],
            "Low (10%)": o["low"],
            "High (90%)": o["high"],
            "Change %": o["change_pct"],
        })
    table = pd.DataFrame(rows)
    return table.sort_values("Change %", ascending=False).reset_index(drop=True) if not table.empty else table


def forecast_figure(history: pd.DataFrame | None, forecast: pd.DataFrame, title: str) -> go.Figure:
    """History line, then the median forecast with its 10-90% band, joined at the last observed month.

    Without history (older forecasts saved before history was recorded) only the forecast is drawn.
    """
    forecast = forecast.sort_values("date")
    has_history = history is not None and not history.empty
    if has_history:
        history = history.sort_values("date")
        anchor = history.iloc[[-1]]
        dates = pd.concat([anchor["date"], forecast["date"]])
        median = pd.concat([anchor["median_listing_price"], forecast["median_forecast"]])
        low = pd.concat([anchor["median_listing_price"], forecast["q10"]])
        high = pd.concat([anchor["median_listing_price"], forecast["q90"]])
    else:
        dates, median, low, high = forecast["date"], forecast["median_forecast"], forecast["q10"], forecast["q90"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=dates, y=high, mode="lines", line={"width": 0}, hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(
        x=dates, y=low, mode="lines", line={"width": 0}, fill="tonexty", fillcolor=BAND_COLOR,
        name="Likely range (10-90%)", hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra>10%</extra>",
    ))
    if has_history:
        fig.add_trace(go.Scatter(
            x=history["date"], y=history["median_listing_price"], mode="lines", name="Actual",
            line={"color": HISTORY_COLOR, "width": 2.5}, hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra>Actual</extra>",
        ))
        fig.add_vline(x=anchor["date"].iloc[0], line={"color": "#a0aec0", "dash": "dot", "width": 1})
    fig.add_trace(go.Scatter(
        x=dates, y=median, mode="lines+markers", name="Forecast", line={"color": FORECAST_COLOR, "width": 2.5,
                                                                        "dash": "dash"},
        marker={"size": 5}, hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra>Forecast</extra>",
    ))
    fig.update_layout(
        title=title, hovermode="x unified", margin={"l": 10, "r": 10, "t": 50, "b": 10}, height=420,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0},
        yaxis={"tickprefix": "$", "tickformat": ",.0f", "title": None}, xaxis={"title": None},
    )
    return fig


def method_name(method: str) -> str:
    return METHOD_NAMES.get(method, method.replace("_", " ").capitalize())


def method_labels(others: pd.DataFrame, recipes: dict[str, Any], published_id: str) -> dict[str, str]:
    """Names for the methods in ``others``. Machine-learning ones also say what they are averaged from.

    ``recipes`` is what was saved with the forecast (empty for older months).
    """
    labels = {}
    for method in others["method"].unique():
        labels[method] = method_name(method)
        parts = (recipes.get(method) or UNRECORDED_METHODS.get(method) or {}).get("parts") or []
        if any(p.get("algorithm") for p in parts):
            mix = [
                f"{p['weight']:.0%} "
                + (p.get("algorithm") or ("published" if p["id"] == published_id else method_name(p["id"]).lower()))
                for p in parts
            ]
            labels[method] += f" ({' + '.join(mix)})"
    return labels


def methods_figure(
    history: pd.DataFrame | None, published: pd.DataFrame, others: pd.DataFrame, labels: dict[str, str], title: str
) -> go.Figure:
    """The published forecast with its range, plus a line for each other method (``others``: one area only).

    Only the last two years of history are drawn, so that forecasts close to each other can be told apart.
    """
    if history is not None and not history.empty:
        history = history[history["date"] > history["date"].max() - pd.DateOffset(months=24)]
    fig = forecast_figure(history, published, title)
    fig.data[-1].name = "Published forecast"
    for color, (method, rows) in zip(OTHER_COLORS, others.groupby("method", sort=False)):
        rows = rows.sort_values("date")
        dates, values = rows["date"], rows["forecast"]
        if history is not None and not history.empty:
            newest = history.sort_values("date").iloc[[-1]]
            dates, values = pd.concat([newest["date"], dates]), pd.concat([newest["median_listing_price"], values])
        fig.add_trace(go.Scatter(
            x=dates, y=values, mode="lines", name=labels[method], line={"color": color, "width": 2, "dash": "dot"},
            hovertemplate="%{x|%b %Y}: $%{y:,.0f}<extra>" + labels[method] + "</extra>",
        ))
    fig.update_layout(legend={"yanchor": "top", "y": -0.1})  # too many entries to fit beside the title
    return fig


def methods_table(
    published: pd.DataFrame, others: pd.DataFrame, tests: pd.DataFrame, labels: dict[str, str], published_id: str,
    area: str, current: float | None,
) -> pd.DataFrame:
    """One row per method: its last forecast month, change from ``current``, and average past errors."""
    last = published["date"].max()
    ends = {published_id: float(published.loc[published["date"] == last, "median_forecast"].iloc[0])}
    ends.update(others[others["date"] == last].set_index("method")["forecast"].astype(float))
    errors = tests.pivot(index="method", columns="period", values="us_error" if area == "us" else "state_error")
    return pd.DataFrame([
        {
            "Method": "Published forecast" if method == published_id else labels[method],
            "Forecast": value,
            "Change %": (value / current - 1) * 100 if current else None,
            "Error, last 3 years": errors["Recent"].get(method) if "Recent" in errors else None,
            "Error, 2021-22 boom": errors["Boom"].get(method) if "Boom" in errors else None,
        }
        for method, value in ends.items()
    ])


def comparison_figure(history: pd.DataFrame | None, forecasts: pd.DataFrame) -> go.Figure:
    """Several states on one chart (actual solid, forecast dashed), without bands to stay readable."""
    fig = go.Figure()
    palette = px.colors.qualitative.D3
    for i, (state, forecast) in enumerate(forecasts.groupby("state")):
        color = palette[i % len(palette)]
        forecast = forecast.sort_values("date")
        state_history = (
            history[history["state"] == state].sort_values("date") if history is not None else pd.DataFrame()
        )
        if state_history.empty:
            fig.add_trace(go.Scatter(
                x=forecast["date"], y=forecast["median_forecast"], mode="lines", name=f"{state_name(state)} forecast",
                line={"color": color, "width": 2, "dash": "dash"}, hovertemplate="%{x|%b %Y}: $%{y:,.0f} (forecast)",
            ))
            continue
        anchor = state_history.iloc[[-1]]
        fig.add_trace(go.Scatter(
            x=state_history["date"], y=state_history["median_listing_price"], mode="lines",
            name=state_name(state), legendgroup=state, line={"color": color, "width": 2},
            hovertemplate="%{x|%b %Y}: $%{y:,.0f}",
        ))
        fig.add_trace(go.Scatter(
            x=pd.concat([anchor["date"], forecast["date"]]),
            y=pd.concat([anchor["median_listing_price"], forecast["median_forecast"]]),
            mode="lines", name=f"{state_name(state)} forecast", legendgroup=state, showlegend=False,
            line={"color": color, "width": 2, "dash": "dash"}, hovertemplate="%{x|%b %Y}: $%{y:,.0f} (forecast)",
        ))
    fig.update_layout(
        hovermode="x unified", height=460, margin={"l": 10, "r": 10, "t": 30, "b": 10},
        yaxis={"tickprefix": "$", "tickformat": ",.0f", "title": None}, xaxis={"title": None},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.0, "x": 0},
    )
    return fig


def change_map(table: pd.DataFrame) -> go.Figure:
    """US choropleth of the forecast 12-month % change by state."""
    data = table.assign(code=table["state"].str.upper())
    # Cap the colour scale at the 90th percentile so one outlier state doesn't wash out the rest
    # (hover still shows the exact value).
    limit = max(float(data["Change %"].abs().quantile(0.9)), 1.0)
    fig = px.choropleth(
        data, locations="code", locationmode="USA-states", color="Change %", scope="usa",
        color_continuous_scale="RdBu_r", range_color=(-limit, limit), hover_name="State",
        hover_data={"code": False, "Change %": ":+.1f", "Current median": ":$,.0f", "Forecast median": ":$,.0f"},
    )
    fig.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0}, height=430,
                      coloraxis_colorbar={"title": "12-mo %", "ticksuffix": "%"})
    return fig


def accuracy_by_horizon(summary: dict) -> pd.DataFrame:
    rows = [
        {"Months ahead": int(h), "MAPE %": m.get("mape"), "Inside 10-90% range": m.get("interval_coverage"),
         "Bias %": m.get("bias_pct"), "Observations": m.get("n")}
        for h, m in (summary.get("by_horizon") or {}).items()
    ]
    return pd.DataFrame(rows).sort_values("Months ahead") if rows else pd.DataFrame()


def accuracy_figure(by_horizon: pd.DataFrame) -> go.Figure:
    fig = go.Figure(go.Bar(
        x=by_horizon["Months ahead"], y=by_horizon["MAPE %"], marker_color=FORECAST_COLOR,
        hovertemplate="%{x} months ahead: %{y:.2f}% avg error<extra></extra>",
    ))
    fig.update_layout(height=300, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      xaxis={"title": "Months ahead", "dtick": 1}, yaxis={"title": "Avg % error", "ticksuffix": "%"})
    return fig
