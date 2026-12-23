"""Published forecast tables and the helpers shared by every forecaster (no PyTorch needed)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from housing_forecast.config import Config
from housing_forecast.features import LISTING_WEIGHT


@dataclass
class Forecast:
    state: pd.DataFrame
    national: pd.DataFrame
    last_observed_date: pd.Timestamp


def quantile_column(q: float) -> str:
    return "median_forecast" if np.isclose(q, 0.5) else f"q{round(q * 100):02d}"


def interval_quantiles(config: Config) -> tuple[float, float]:
    """Lower/upper quantile of the central ``forecast.interval_coverage`` range, e.g. (0.1, 0.9)."""
    tail = (1 - config.forecast.interval_coverage) / 2
    return round(tail, 6), round(1 - tail, 6)


def national_weights(frame: pd.DataFrame, idx: int, weighting: str) -> pd.Series:
    """State weights as known in month ``idx``."""
    latest = frame.loc[frame["time_idx"] == idx].set_index("state")
    if weighting == "listings" and LISTING_WEIGHT in latest:
        return latest[LISTING_WEIGHT].astype(float)
    if weighting not in ("listings", "equal"):
        raise ValueError(f"Unknown national weighting {weighting!r}; expected 'listings' or 'equal'.")
    return pd.Series(1.0, index=latest.index)
