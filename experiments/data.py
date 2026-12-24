"""Prices and extra features for experiments: months x series, where series = states (A-Z), then the US."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from housing_forecast.config import Config
from housing_forecast.features import (
    LISTING_WEIGHT,
    aggregate_to_state,
    official_us_prices,
    prepare_county_frame,
    state_panel,
)

logger = logging.getLogger(__name__)

US = "us"
MARKET = "market"
ECONOMY = "economy"

# (group, column, months of publication delay, transforms). Transforms: level, or change over 3 or 12
# months, as a difference ("diff") or in log terms ("growth").
# Left out: ranks and average price (repeat other columns), and births, deaths and other raw population
# counts (mostly state size).
FEATURES = [
    (MARKET, "active_listing_count", 0, ("growth3", "growth12")),
    (MARKET, "new_listing_count", 0, ("growth12",)),
    (MARKET, "pending_listing_count", 0, ("growth12",)),
    (MARKET, "median_days_on_market", 0, ("growth12",)),
    (MARKET, "median_listing_price_per_square_foot", 0, ("growth12",)),
    (MARKET, "median_square_feet", 0, ("growth12",)),
    (MARKET, "price_reduced_share", 0, ("level", "diff12")),
    (MARKET, "price_increased_share", 0, ("level", "diff12")),
    (MARKET, "pending_ratio", 0, ("level", "diff12")),
    (MARKET, "hotness_score", 0, ("level", "diff12")),
    (MARKET, "supply_score", 0, ("level", "diff12")),
    (MARKET, "demand_score", 0, ("level", "diff12")),
    (MARKET, "page_view_count_per_property_vs_us", 0, ("level",)),
    (MARKET, "median_dom_vs_us", 0, ("level",)),
    (MARKET, "median_listing_price_vs_us", 0, ("level",)),
    (ECONOMY, "U_S_30_year_FRM", 0, ("level", "diff3", "diff12")),
    # Inflation and permits come out after the monthly forecast can run, so last month's are used.
    (ECONOMY, "unemployment_rate", 1, ("level", "diff12")),
    (ECONOMY, "cpi", 1, ("growth12",)),
    (ECONOMY, "building_permits", 1, ("growth12",)),
    # Census estimates are already delayed until published when the dataset is built.
    (ECONOMY, "population", 0, ("growth12",)),
    (ECONOMY, "net_migration_rate", 0, ("level",)),
    (ECONOMY, "domestic_migration_rate", 0, ("level",)),
]


def load_prices(raw: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Official prices by month, one column per state and a last one for the US."""
    prices = state_panel(raw, config).pivot(index="date", columns="state", values=config.features.target).ffill()
    us = official_us_prices(raw, config)
    if us is None:
        raise ValueError("Experiments need the official prices; run `housing-forecast ingest` first.")
    return prices.assign(**{US: us.reindex(prices.index)})


def _transform(values: pd.DataFrame, name: str) -> pd.DataFrame:
    if name == "level":
        return values
    kind, months = name.rstrip("0123456789"), int(name.lstrip("abcdefghijklmnopqrstuvwxyz"))
    if kind == "growth":
        values = np.log(values.where(values > 0))
    return values - values.shift(months)


def load_features(raw: pd.DataFrame, config: Config, groups: tuple[str, ...]) -> tuple[np.ndarray, list[str]]:
    """Features (months x series x feature) and their names. Row ``t`` only uses what was out by month ``t``.

    States average their counties; the US averages the states by number of active listings.
    """
    county = prepare_county_frame(raw, config)
    state = aggregate_to_state(county, config.features.target, config.features.aggregation)
    weights = state.pivot(index="date", columns="state", values=LISTING_WEIGHT)
    layers, names = [], []
    for group, column, delay, transforms in FEATURES:
        if group not in groups:
            continue
        if column in state:
            values = state.pivot(index="date", columns="state", values=column)
        else:
            logger.warning("The dataset has no %s; LightGBM will ignore it.", column)
            values = weights * np.nan
        known = weights.where(values.notna())
        values = values.assign(**{US: (values * known).sum(axis=1, min_count=1) / known.sum(axis=1)}).shift(delay)
        for transform in transforms:
            layers.append(_transform(values, transform).to_numpy(dtype=float))
            names.append(f"{column}_{transform}")
    return np.stack(layers, axis=-1), names
