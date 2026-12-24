"""LightGBM on price history and optional extra features: one model
per month ahead, shared by all series, refit at every forecast date.

It predicts the price change from the forecast date, so it can learn how far recent growth carries on.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from housing_forecast.config import Config
from housing_forecast.seasonal import SEASON_LENGTH

# Small trees: at most about 5,000 overlapping rows are available. Set once, not tuned on the replay.
TREES = 100
PARAMS = {
    "objective": "l2",
    "learning_rate": 0.05,
    "num_leaves": 8,
    "min_data_in_leaf": 50,
    "deterministic": True,
    "force_row_wise": True,
    "verbosity": -1,
}


def features(log_prices: np.ndarray, t: int, ahead: int) -> np.ndarray:
    """What is known in month ``t`` when forecasting ``t + ahead`` (at most 12 months), one row per series."""
    now = log_prices[t]
    n = len(now)
    year_growth = now - log_prices[t - 12]
    angle = 2 * np.pi * (t % SEASON_LENGTH) / SEASON_LENGTH
    return np.column_stack([
        now - log_prices[t - 1],
        now - log_prices[t - 3],
        now - log_prices[t - 6],
        year_growth,
        log_prices[t + ahead - 12] - log_prices[t - 12],  # the same months' change a year earlier
        np.full(n, year_growth.mean()),
        np.full(n, np.sin(angle)),
        np.full(n, np.cos(angle)),
    ])


def build(config: Config) -> Callable[..., np.ndarray]:
    import lightgbm as lgb  # on use, so other methods run where it isn't installed

    params = {**PARAMS, "seed": config.seed}

    def forecast(log_prices: np.ndarray, horizon: int, extra: np.ndarray | None = None) -> np.ndarray:
        """``extra``: months x series x feature, for the same months and series as ``log_prices``."""
        def inputs(t: int, ahead: int) -> np.ndarray:
            own = features(log_prices, t, ahead)
            return own if extra is None else np.hstack([own, extra[t]])

        if horizon > SEASON_LENGTH:
            raise ValueError(f"LightGBM features support at most {SEASON_LENGTH} months ahead.")
        last = len(log_prices) - 1
        out = []
        for ahead in range(1, horizon + 1):
            months = range(12, last - ahead + 1)  # only changes that have already happened
            x = np.vstack([inputs(t, ahead) for t in months])
            y = np.concatenate([log_prices[t + ahead] - log_prices[t] for t in months])
            model = lgb.train(params, lgb.Dataset(x, y), num_boost_round=TREES)
            out.append(log_prices[last] + model.predict(inputs(last, ahead)))
        return np.stack(out)

    return forecast
