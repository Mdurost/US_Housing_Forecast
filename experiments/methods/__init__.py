"""Forecasting methods being tried out. Add a module here and list it in ``METHODS``."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from experiments.data import ECONOMY, MARKET
from experiments.methods import fading_trend, light_gbm
from housing_forecast.config import Config


@dataclass(frozen=True)
class Method:
    """``build(config)`` returns ``forecast(log_prices, horizon)``: months x series in, horizon x series out.

    The replay only passes prices known at the forecast date, so a method can't look ahead.
    ``pooled`` methods learn from all series at once, so the US price is forecast together with the states.
    Pooled methods can ask for feature groups (see ``experiments.data``), passed as a third argument that
    is also cut off at the forecast date.
    ``algorithm`` names the machine learning used (None = no training); the dashboard shows it.
    """

    label: str
    build: Callable[[Config], Callable[..., np.ndarray]]
    pooled: bool = False
    features: tuple[str, ...] = ()
    algorithm: str | None = None


def _light_gbm(label: str, *features: str) -> Method:
    return Method(label, light_gbm.build, pooled=True, features=features, algorithm="LightGBM")


METHODS = {
    "fading_trend": Method("Published + fading trend", fading_trend.build),
    "light_gbm": _light_gbm("LightGBM"),
    "light_gbm_market": _light_gbm("LightGBM + market", MARKET),
    "light_gbm_economy": _light_gbm("LightGBM + economy", ECONOMY),
    "light_gbm_all": _light_gbm("LightGBM + market + economy", MARKET, ECONOMY),
}
