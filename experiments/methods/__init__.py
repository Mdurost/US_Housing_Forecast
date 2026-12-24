"""Forecasting methods being tried out. Add a module here and list it in ``METHODS``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from experiments.methods import fading_trend, light_gbm
from housing_forecast.config import Config


@dataclass(frozen=True)
class Method:
    """``build(config)`` returns ``forecast(log_prices, horizon)``: months x series in, horizon x series out.

    The replay only passes prices known at the forecast date, so a method can't look ahead.
    ``pooled`` methods learn from all series at once, so the US price is forecast together with the states.
    """

    label: str
    build: Callable[[Config], Callable[[np.ndarray, int], np.ndarray]]
    pooled: bool = False


METHODS = {
    "fading_trend": Method("Published + fading trend", fading_trend.build),
    "light_gbm": Method("LightGBM", light_gbm.build, pooled=True),
}
