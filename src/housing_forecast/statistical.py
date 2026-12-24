"""The published forecast unless a trained model has earned its place.

Every run replays both statistical methods over past forecast dates, publishes the better one, and
sets the likely range from the errors it really made. At each past date only data up to that date
is used, for the forecast and for its range.

Caveat: past months are later revised by Realtor.com and the replay uses the revised values.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from housing_forecast.calibration import conformal_quantile
from housing_forecast.config import Config
from housing_forecast.features import LISTING_WEIGHT, official_us_prices, state_panel, time_index
from housing_forecast.seasonal import level_plus_season, seasonal_naive
from housing_forecast.tables import Forecast, interval_quantiles, national_weights, quantile_column

logger = logging.getLogger(__name__)

LEVEL_SEASON = "level_season"
SEASONAL_NAIVE = "seasonal_naive"
PERSISTENCE = "persistence"
LABELS = {
    LEVEL_SEASON: "Recent price level + usual seasonal pattern",
    SEASONAL_NAIVE: "Same month last year",
    PERSISTENCE: "No change from today",
}
MIN_CALIBRATION_ORIGINS = 10


@dataclass
class Replay:
    """Log errors (actual - forecast) of one method: origin x horizon x state, NaN where not realized."""

    state: np.ndarray
    national: np.ndarray


@dataclass
class StatisticalForecast:
    method: str
    forecast: Forecast
    history: pd.DataFrame
    backtest: dict[str, Any]
    national_history: pd.DataFrame | None = None  # only when the US price has its own series

    @property
    def label(self) -> str:
        return LABELS[self.method]


def _methods(config: Config) -> dict[str, Callable[[np.ndarray, int], np.ndarray]]:
    s = config.statistical
    return {
        LEVEL_SEASON: lambda v, h: level_plus_season(v, h, s.level_months, s.seasonal_shrinkage),
        SEASONAL_NAIVE: seasonal_naive,
        PERSISTENCE: lambda v, h: np.repeat(v[-1:], h, axis=0),
    }


def replay(
    method: Callable[[np.ndarray, int], np.ndarray], log_prices: np.ndarray, weights: np.ndarray,
    horizon: int, first_origin: int,
) -> Replay:
    """Forecast from every past month since ``first_origin`` and compare with what happened."""
    months, states = log_prices.shape
    state = np.full((months, horizon, states), np.nan)
    national = np.full((months, horizon), np.nan)
    for origin in range(first_origin, months - 1):
        predicted = method(log_prices[: origin + 1], horizon)
        steps = min(horizon, months - 1 - origin)
        actual = log_prices[origin + 1 : origin + 1 + steps]
        state[origin, :steps] = actual - predicted[:steps]
        # Same weights for forecast and actual, so a changing listing mix isn't counted as an error.
        w = weights[origin] / weights[origin].sum()
        national[origin, :steps] = np.log((np.exp(actual) @ w) / (np.exp(predicted[:steps]) @ w))
    return Replay(state, national)


def half_widths(errors: np.ndarray, origin: int, window: int, coverage: float) -> np.ndarray | None:
    """Log half-width of the range per horizon (x state), from errors already known at ``origin``.

    States share one conformal quantile scaled by how variable each has been, half-way pulled
    towards the average state. Ranges never get narrower further into the future.
    """
    by_state = errors.ndim == 3
    widths = []
    for h in range(1, errors.shape[1] + 1):
        # A forecast h months ahead made at t is only known to be right or wrong at t + h.
        known = np.abs(errors[max(0, origin - h - window + 1) : origin - h + 1, h - 1])
        known = known[~np.isnan(known).reshape(len(known), -1).any(axis=1)]
        if len(known) < MIN_CALIBRATION_ORIGINS:
            return None
        scale = 0.5 + 0.5 * known.mean(axis=0) / known.mean() if by_state else 1.0
        widths.append(conformal_quantile((known / scale).ravel(), coverage) * scale)
    return np.maximum.accumulate(np.array(widths), axis=0)


def _mape(errors: np.ndarray, axis=None) -> np.ndarray:
    """Mean absolute error in percent of the actual price, from log errors."""
    return np.nanmean(np.abs(np.exp(-errors) - 1), axis=axis) * 100


def _coverage(errors: np.ndarray, origins: range, window: int, coverage: float) -> tuple[np.ndarray, int]:
    """Share of actuals inside the range that would have been published at each origin, by horizon."""
    inside = np.full((len(origins), errors.shape[1]), np.nan)
    checked = 0
    for i, origin in enumerate(origins):
        widths = half_widths(errors, origin, window, coverage)
        if widths is None:
            continue
        checked += 1
        hit = np.where(np.isnan(errors[origin]), np.nan, np.abs(errors[origin]) <= widths)
        realized = ~np.isnan(hit).reshape(len(hit), -1).any(axis=1)
        inside[i, realized] = hit[realized].reshape(realized.sum(), -1).mean(axis=1)
    return inside, checked


def statistical_forecast(raw: pd.DataFrame, config: Config) -> StatisticalForecast:
    s, target = config.statistical, config.features.target
    horizon, coverage = config.dataset.max_prediction_length, config.forecast.interval_coverage
    frame = state_panel(raw, config)
    frame["time_idx"] = time_index(frame["date"], frame["date"].min())
    prices = frame.pivot(index="time_idx", columns="state", values=target).sort_index()
    latest = int(prices.index.max())
    if prices.index.tolist() != list(range(latest + 1)) or prices.loc[latest].isna().any():
        raise ValueError("State prices must be available for every month, and for every state in the newest month.")
    prices = prices.ffill()
    if prices.iloc[: s.min_history_months].isna().any().any():
        raise ValueError("Some states have no early price history.")
    if len(prices) <= s.min_history_months + horizon + MIN_CALIBRATION_ORIGINS:
        raise ValueError(f"Only {len(prices)} months of history; not enough to test the forecast.")
    log_prices = np.log(prices.to_numpy())
    weights = np.stack([
        national_weights(frame, idx, config.forecast.national_weighting).reindex(prices.columns).fillna(0)
        for idx in prices.index
    ])

    dates = frame.drop_duplicates("time_idx").set_index("time_idx")["date"].sort_index()

    methods = _methods(config)
    replays = {k: replay(m, log_prices, weights, horizon, s.min_history_months - 1) for k, m in methods.items()}
    us_prices = official_us_prices(raw, config)
    if us_prices is not None:
        # The US median is forecast from its own history: averaging state medians doesn't give it.
        us_prices = us_prices.reindex(pd.DatetimeIndex(dates))
        if us_prices.isna().any():
            raise ValueError("The official US price must be available for every month.")
        log_us = np.log(us_prices.to_numpy())[:, None]
        for k, m in methods.items():
            replays[k].national = replay(m, log_us, np.ones_like(log_us), horizon, s.min_history_months - 1).national
    origins = range(max(s.min_history_months - 1, latest - s.evaluation_origins), latest)
    scores = {k: _mape(r.state[origins.start : origins.stop], axis=(1, 2)) for k, r in replays.items()}
    wins = int((scores[LEVEL_SEASON] < scores[SEASONAL_NAIVE]).sum())
    better = scores[LEVEL_SEASON].mean() < scores[SEASONAL_NAIVE].mean() and wins > len(origins) / 2
    method = LEVEL_SEASON if better else SEASONAL_NAIVE
    chosen = replays[method]

    state_inside, checked = _coverage(chosen.state, origins, s.calibration_origins, coverage)
    national_inside, _ = _coverage(chosen.national, origins, s.calibration_origins, coverage)
    recent = {k: r.state[origins.start : origins.stop] for k, r in replays.items()}

    def rounded(value: float) -> float | None:
        return None if np.isnan(value) else round(float(value), 4)

    backtest = {
        "first_forecast_date": f"{dates[origins.start]:%Y-%m}",
        "last_forecast_date": f"{dates[origins.stop - 1]:%Y-%m}",
        "n_forecast_dates": len(origins),
        "n_range_checks": checked,
        "beats_seasonal_naive_dates": wins,
        "mape": {k: rounded(_mape(v)) for k, v in recent.items()},
        "national_mape": {k: rounded(_mape(r.national[origins.start : origins.stop])) for k, r in replays.items()},
        "state_coverage": rounded(np.nanmean(state_inside)),
        "national_coverage": rounded(np.nanmean(national_inside)),
        "by_horizon": {
            str(h + 1): {
                "n": int((~np.isnan(recent[method][:, h])).sum()),
                "mape": rounded(_mape(recent[method][:, h])),
                "interval_coverage": rounded(np.nanmean(state_inside[:, h])),
            }
            for h in range(horizon)
        },
    }

    median = np.exp(methods[method](log_prices, horizon))
    state_width = half_widths(chosen.state, latest, s.calibration_origins, coverage)
    national_width = half_widths(chosen.national, latest, s.calibration_origins, coverage)
    if us_prices is None:
        national_median = median @ (weights[-1] / weights[-1].sum())
    else:
        national_median = np.exp(methods[method](log_us, horizon))[:, 0]
    last_date = dates[latest]
    future = [last_date + pd.DateOffset(months=h) for h in range(1, horizon + 1)]
    lower, upper = (quantile_column(q) for q in interval_quantiles(config))
    states = prices.columns.to_numpy()
    state_table = pd.DataFrame({
        "state": np.repeat(states, horizon),
        "date": future * len(states),
        lower: (median * np.exp(-state_width)).T.ravel(),
        "median_forecast": median.T.ravel(),
        upper: (median * np.exp(state_width)).T.ravel(),
    })
    national_table = pd.DataFrame({
        "date": future,
        lower: national_median * np.exp(-national_width),
        "median_forecast": national_median,
        upper: national_median * np.exp(national_width),
    })
    logger.info(
        "Statistical forecast: %s | error over %d past forecast dates %.2f%% (same month last year %.2f%%, "
        "no change %.2f%%) | range held %.0f%% of state prices (target %.0f%%)",
        LABELS[method], len(origins), backtest["mape"][method], backtest["mape"][SEASONAL_NAIVE],
        backtest["mape"][PERSISTENCE], 100 * backtest["state_coverage"], 100 * coverage,
    )
    columns = ["state", "date", target] + ([LISTING_WEIGHT] if LISTING_WEIGHT in frame else [])
    national_history = None if us_prices is None else us_prices.rename_axis("date").reset_index()
    return StatisticalForecast(
        method, Forecast(state_table, national_table, last_date), frame[columns], backtest, national_history
    )
