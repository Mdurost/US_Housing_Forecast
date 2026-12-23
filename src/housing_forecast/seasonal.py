"""Simple statistical forecasts of state prices. All inputs are log prices, months x states."""

from __future__ import annotations

import numpy as np
import pandas as pd

SEASON_LENGTH = 12


def seasonal_naive(log_prices: np.ndarray, horizon: int) -> np.ndarray:
    """Same month last year, for the ``horizon`` months after the last row."""
    if horizon > SEASON_LENGTH:
        raise ValueError(f"Seasonal naive supports at most {SEASON_LENGTH} months ahead.")
    return log_prices[-SEASON_LENGTH:][:horizon]


def seasonal_pattern(log_prices: np.ndarray, shrinkage: float) -> np.ndarray:
    """Typical deviation of each calendar position from trend (12 x states; row = months from the last row, mod 12).

    The trend is a centred 12-month average. States' own patterns are noisy, so they are pulled
    towards the all-state pattern by ``shrinkage`` (0 = own pattern only, 1 = shared pattern only).
    """
    prices = pd.DataFrame(log_prices)
    average = prices.rolling(SEASON_LENGTH).mean()
    trend = ((average + average.shift(-1)) / 2).shift(-(SEASON_LENGTH // 2 - 1))
    position = (np.arange(len(prices)) - (len(prices) - 1)) % SEASON_LENGTH
    pattern = (prices - trend).groupby(position).mean().reindex(range(SEASON_LENGTH)).fillna(0.0).to_numpy()
    pattern = pattern - pattern.mean(axis=0)
    return (1 - shrinkage) * pattern + shrinkage * pattern.mean(axis=1, keepdims=True)


def level_plus_season(
    log_prices: np.ndarray, horizon: int, level_months: int = 3, shrinkage: float = 0.5
) -> np.ndarray:
    """Seasonally adjusted average of the last ``level_months``, plus the usual pattern for each future month."""
    pattern = seasonal_pattern(log_prices, shrinkage)
    level = np.mean([log_prices[-1 - k] - pattern[-k % SEASON_LENGTH] for k in range(level_months)], axis=0)
    return np.stack([level + pattern[h % SEASON_LENGTH] for h in range(1, horizon + 1)])
