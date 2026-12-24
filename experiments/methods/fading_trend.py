"""The published method plus last year's growth, fading a little more each month ahead."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from housing_forecast.config import Config
from housing_forecast.seasonal import SEASON_LENGTH, level_plus_season

FADE = 0.9  # each month ahead adds 90% of the growth the month before it did


def build(config: Config) -> Callable[[np.ndarray, int], np.ndarray]:
    s = config.statistical

    def forecast(log_prices: np.ndarray, horizon: int) -> np.ndarray:
        base = level_plus_season(log_prices, horizon, s.level_months, s.seasonal_shrinkage)
        recent = log_prices[-3:].mean(axis=0)
        year_ago = log_prices[-3 - SEASON_LENGTH : -SEASON_LENGTH].mean(axis=0)
        monthly_growth = (recent - year_ago) / SEASON_LENGTH
        return base + np.cumsum(FADE ** np.arange(1, horizon + 1))[:, None] * monthly_growth

    return forecast
