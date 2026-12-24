"""Feature engineering for the state-level TFT, split into fit (training) and transform (inference).

Ported from the "Data cleaning and model prep" section of ``TFT.ipynb``. Everything that is
learned from data (dropped correlated columns, imputation medians, missingness indicators,
``time_idx`` origin) is captured in a :class:`FeatureSpec` so inference reproduces training.
"""

from __future__ import annotations

import dataclasses
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import holidays
import numpy as np
import pandas as pd

from housing_forecast.clean import STATE_PRICE, US_PRICE, drop_lag_columns
from housing_forecast.config import OFFICIAL, Config

logger = logging.getLogger(__name__)

GROUP_COLUMNS = ["state", "year", "month", "is_holiday"]
STATIC_CATEGORICALS = ["state"]
KNOWN_CATEGORICALS = ["month", "is_holiday"]
KNOWN_REALS = ["time_idx"]
INDICATOR_SUFFIX = "_was_missing"
# Helper columns carried from county to state level; never model features.
LISTINGS = "_listings"
TARGET_WEIGHT = "_target_weight"
COUNTY_ID = "_county"
LISTING_WEIGHT = "listing_weight"  # state-level total active listings (national weights)
HELPER_COLUMNS = {LISTINGS, TARGET_WEIGHT, COUNTY_ID, LISTING_WEIGHT, STATE_PRICE, US_PRICE}


@dataclass
class FeatureSpec:
    target: str
    start_date: str
    training_cutoff: int
    dropped_correlated_columns: list[str]
    impute_columns: list[str]
    impute_medians: dict[str, float]
    missing_indicator_columns: list[str]
    time_varying_unknown_reals: list[str]
    static_categoricals: list[str] = field(default_factory=lambda: list(STATIC_CATEGORICALS))
    time_varying_known_categoricals: list[str] = field(default_factory=lambda: list(KNOWN_CATEGORICALS))
    time_varying_known_reals: list[str] = field(default_factory=lambda: list(KNOWN_REALS))
    last_observed_date: str | None = None
    # Target definition. Defaults reproduce models trained before these options existed.
    aggregation: str = "mean"
    target_cleaning: dict[str, float] | None = None
    holdout_months: int = 12

    def save(self, path: Path | str) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> FeatureSpec:
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


def target_rules(config: Config) -> dict[str, float] | None:
    """County cleaning rules behind the configured target; official prices need none."""
    feats = config.features
    return dict(feats.target_cleaning) if feats.target_cleaning and feats.aggregation != OFFICIAL else None


def sanitize_column_names(columns: pd.Index) -> pd.Index:
    return (
        pd.Index(columns.astype(str))
        .str.replace(r"[^0-9A-Za-z_]+", "_", regex=True)
        .str.replace(r"_+", "_", regex=True)
        .str.strip("_")
    )


def holiday_month_flags(dates: pd.Series) -> pd.Series:
    """Return "1" for months containing a US federal holiday, else "0"."""
    months = pd.to_datetime(dates).dt.to_period("M")
    years = sorted(months.dt.year.unique().tolist())
    holiday_months = {pd.Timestamp(day).to_period("M") for day in holidays.US(years=years)}
    return months.isin(holiday_months).astype("int8").astype(str)


def prepare_county_frame(
    df: pd.DataFrame, config: Config, cleaning: dict[str, float] | None = None
) -> pd.DataFrame:
    """County-level preparation: filtering, calendar features, column hygiene, target cleaning.

    Adds helper columns ``_listings`` (active listings) and ``_target_weight`` used by
    :func:`aggregate_to_state`. With ``cleaning`` set, implausible target values become NaN
    (the county still contributes its covariates).
    """
    feats = config.features
    target = feats.target
    df = df.sort_values(["state", "date"])
    df = df.dropna(subset=[target]).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df, _ = drop_lag_columns(df)
    df = df[df["date"] >= pd.Timestamp(feats.min_date)].copy()

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["date"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df = df.drop(columns=[c for c in df.columns if c == "is_holiday" or c.startswith("is_holiday_")])
    df["is_holiday"] = holiday_month_flags(df["date"]).to_numpy()

    df = df.loc[:, ~df.columns.duplicated()]
    df["month"] = df["month"].astype(str)
    df.columns = sanitize_column_names(df.columns)

    weight_column = sanitize_column_names(pd.Index([feats.weight_column]))[0]
    listings = pd.to_numeric(df[weight_column], errors="coerce") if weight_column in df else pd.Series(1.0, df.index)
    df[LISTINGS] = listings.fillna(0).clip(lower=0)
    df[TARGET_WEIGHT] = df[LISTINGS]
    df[COUNTY_ID] = df["county_fips"].astype(str) if "county_fips" in df else df["state"].astype(str)
    if cleaning:
        df = clean_target(df, target, cleaning)
    return df.drop(columns=feats.identifier_columns, errors="ignore")


def target_cleaning_mask(df: pd.DataFrame, target: str, rules: dict[str, float]) -> pd.Series:
    """True where a county's target value should be treated as missing.

    The outlier test is causal: each value is compared with the same county's median over the
    previous 12 months, so cleaning a month never depends on later data.
    """
    values = df[target]
    bad = pd.Series(False, index=df.index)
    if rules.get("min_listings"):
        bad |= df[LISTINGS] < rules["min_listings"]
    if rules.get("min_price") is not None:
        bad |= values < rules["min_price"]
    if rules.get("max_price") is not None:
        bad |= values > rules["max_price"]
    ratio = rules.get("max_ratio_to_trailing_median")
    if ratio:
        ordered = df[[COUNTY_ID, "date", target]].sort_values([COUNTY_ID, "date"])
        previous = ordered.groupby(COUNTY_ID, sort=False)[target].shift(1)
        trailing = (
            previous.groupby(ordered[COUNTY_ID], sort=False)
            .rolling(12, min_periods=3)
            .median()
            .reset_index(level=0, drop=True)
            .reindex(df.index)
        )
        relative = values / trailing
        bad |= (relative > ratio) | (relative < 1 / ratio)
    return bad


def clean_target(df: pd.DataFrame, target: str, rules: dict[str, float]) -> pd.DataFrame:
    """Treat implausible county target values as missing.

    ``quality_flag_weight`` only reproduces targets of older models and forecasts that recorded it.
    """
    df = df.copy()
    df.loc[target_cleaning_mask(df, target, rules), target] = np.nan
    flag_weight = rules.get("quality_flag_weight")
    if flag_weight is not None and "quality_flag" in df:
        df.loc[df["quality_flag"] == 1, TARGET_WEIGHT] *= flag_weight
    return df


def select_correlated_columns(df: pd.DataFrame, threshold: float, target: str) -> list[str]:
    """Pick one member of each numeric feature pair with |corr| > threshold to drop.

    The member with the higher mean absolute correlation to all other features is dropped.
    """
    protected = {"state", "date", "year", "month", "is_holiday", "time_idx", target, *HELPER_COLUMNS}
    numeric_columns = [c for c in df.select_dtypes(include=[np.number]).columns if c not in protected]
    corr_matrix = df[numeric_columns].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    average_abs_corr = corr_matrix.mean()

    to_drop: set[str] = set()
    for column in upper.columns:
        for other in upper.index[upper[column] > threshold].tolist():
            if column in to_drop or other in to_drop:
                continue
            to_drop.add(column if average_abs_corr[column] >= average_abs_corr[other] else other)
    return sorted(to_drop)


def aggregate_to_state(df: pd.DataFrame, target: str | None = None, aggregation: str = "mean") -> pd.DataFrame:
    """County -> state x month. Covariates are averaged; the target follows ``aggregation``.

    ``official`` takes Realtor.com's own state median instead of combining counties.
    ``listing_weighted`` weights each county's median by its active listings, approximating the
    state-wide median listing price. State-months whose counties were all cleaned out have no
    target and are dropped.
    """
    helpers = [c for c in (LISTINGS, TARGET_WEIGHT, COUNTY_ID, STATE_PRICE, US_PRICE) if c in df.columns]
    agg = {
        column: "mean" if pd.api.types.is_numeric_dtype(df[column]) else "max"
        for column in df.columns
        if column not in GROUP_COLUMNS and column not in helpers
    }
    grouped = df.groupby(GROUP_COLUMNS)
    state = grouped.agg(agg)
    if LISTINGS in df:
        state[LISTING_WEIGHT] = grouped[LISTINGS].sum()
    if target is not None and aggregation == "listing_weighted":
        valid = df[target].notna()
        weights = df[TARGET_WEIGHT].where(valid, 0.0)
        weighted_sum = (df[target].fillna(0) * weights).groupby([df[c] for c in GROUP_COLUMNS]).sum()
        weight_total = weights.groupby([df[c] for c in GROUP_COLUMNS]).sum()
        weighted = weighted_sum / weight_total.where(weight_total > 0)
        state[target] = weighted.fillna(state[target])  # no positive weights -> plain mean
    elif target is not None and aggregation == OFFICIAL:
        if STATE_PRICE not in df:
            raise ValueError("The processed data has no official state prices; run `housing-forecast ingest` again.")
        state[target] = grouped[STATE_PRICE].first()
    elif target is not None and aggregation != "mean":
        raise ValueError(f"Unknown aggregation {aggregation!r}; expected 'official', 'listing_weighted' or 'mean'.")
    state = state.reset_index()
    if target is not None:
        state = state.dropna(subset=[target])
    return state


def state_target_series(
    raw: pd.DataFrame, config: Config, aggregation: str = "mean", cleaning: dict[str, float] | None = None
) -> pd.Series:
    """State x month target values for a given target definition, indexed by (state, date)."""
    state = _aggregate_target(raw, config, aggregation, cleaning)
    return state.set_index(["state", "date"])[config.features.target].sort_index()


def state_panel(raw: pd.DataFrame, config: Config) -> pd.DataFrame:
    """State x month prices (configured target definition) and listing weights, without covariates."""
    feats = config.features
    state = _aggregate_target(raw, config, feats.aggregation, target_rules(config))
    return state[["state", "date", feats.target, LISTING_WEIGHT]].sort_values(["state", "date"]).reset_index(drop=True)


def official_us_prices(raw: pd.DataFrame, config: Config) -> pd.Series | None:
    """Realtor.com's US median by month, or None when prices are built from counties instead."""
    if config.features.aggregation != OFFICIAL or US_PRICE not in raw:
        return None
    months = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
    prices = raw.groupby(months)[US_PRICE].first()
    return prices[prices.index >= pd.Timestamp(config.features.min_date)].rename(config.features.target)


def _aggregate_target(
    raw: pd.DataFrame, config: Config, aggregation: str, cleaning: dict[str, float] | None
) -> pd.DataFrame:
    target = config.features.target
    county = prepare_county_frame(raw, config, cleaning)
    keep = [*GROUP_COLUMNS, "date", target, LISTINGS, TARGET_WEIGHT, STATE_PRICE]
    state = aggregate_to_state(county[[c for c in keep if c in county]], target, aggregation)
    state["state"] = state["state"].astype(str)
    return state


def time_index(dates: pd.Series, start_date: pd.Timestamp) -> pd.Series:
    """Months elapsed since ``start_date``."""
    dates = pd.to_datetime(dates)
    return (dates.dt.year * 12 + dates.dt.month) - (start_date.year * 12 + start_date.month)


def add_time_index(df: pd.DataFrame, start_date: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.Timestamp]:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).copy()
    if df.empty:
        raise ValueError("DataFrame is empty after date conversion.")
    if start_date is None:
        start_date = df["date"].min()
    df["time_idx"] = time_index(df["date"], start_date)
    for column in ["state", "month", "is_holiday"]:
        df[column] = df[column].astype(str)
    return df, start_date


def candidate_unknown_reals(df: pd.DataFrame, config: Config) -> list[str]:
    target = config.features.target
    excluded = set(config.features.excluded_unknown_reals) | {target} | HELPER_COLUMNS
    numeric = df.select_dtypes(include=[np.number]).columns
    return [target, *[c for c in numeric if c not in excluded and not c.endswith(INDICATOR_SUFFIX)]]


def apply_imputation(
    df: pd.DataFrame,
    impute_columns: list[str],
    medians: dict[str, float],
    indicator_columns: list[str],
    target: str,
) -> pd.DataFrame:
    """Causal imputation: indicators, within-state forward fill, then training medians."""
    df = df.sort_values(["state", "time_idx"]).reset_index(drop=True)
    target_before = df[target].copy()

    missing_columns = [c for c in impute_columns if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Input data is missing model covariates: {missing_columns}")

    missing_before = df[impute_columns].isna()
    for indicator in indicator_columns:
        source = indicator.removesuffix(INDICATOR_SUFFIX)
        df[indicator] = missing_before[source].astype("float32")

    df[impute_columns] = df.groupby("state", sort=False)[impute_columns].ffill()
    df[impute_columns] = df[impute_columns].fillna(pd.Series(medians, dtype="float64"))

    remaining = df[impute_columns].isna().sum()
    remaining = remaining[remaining > 0]
    if not remaining.empty:
        raise ValueError(f"Imputation left missing values: {remaining.to_dict()}")
    if not df[target].equals(target_before):
        raise AssertionError("Target values changed during covariate imputation.")
    return df


def fit_features(
    df: pd.DataFrame,
    config: Config,
    holdout_months: int | None = None,
    reuse: FeatureSpec | None = None,
) -> tuple[pd.DataFrame, FeatureSpec]:
    """Fit feature state and return the model-ready state x month frame.

    ``holdout_months`` are excluded from everything learned from data (correlated-column
    selection, imputation medians, normalizers): the model trains on ``time_idx <=
    training_cutoff``. Default: one forecast horizon (validation only). ``reuse`` keeps another
    spec's target definition and feature set (used when refitting the same model on all data).
    """
    feats = config.features
    target = feats.target
    horizon = config.dataset.max_prediction_length
    holdout = horizon if holdout_months is None else holdout_months
    aggregation = reuse.aggregation if reuse else feats.aggregation
    cleaning = reuse.target_cleaning if reuse else target_rules(config)

    county = prepare_county_frame(df, config, cleaning)
    last_month = county["date"].max()
    cutoff_date = last_month - pd.DateOffset(months=holdout)
    if reuse:
        dropped = list(reuse.dropped_correlated_columns)
    else:
        # Selection only looks at training months, so held-out data can't influence the features.
        dropped = select_correlated_columns(county[county["date"] <= cutoff_date], feats.corr_threshold, target)
        logger.info("Dropping %d highly correlated features (|r| > %.2f)", len(dropped), feats.corr_threshold)
    state = aggregate_to_state(county.drop(columns=dropped, errors="ignore"), target, aggregation)
    state, start_date = add_time_index(state)
    training_cutoff = int(time_index(pd.Series([cutoff_date]), start_date).iloc[0])
    if training_cutoff < config.dataset.min_encoder_length + horizon:
        raise ValueError(
            f"Only {training_cutoff + 1} training months remain after holding out {holdout}; "
            "use more history or a shorter holdout."
        )

    state = state.sort_values(["state", "time_idx"]).reset_index(drop=True)
    training = state["time_idx"] <= training_cutoff
    if reuse:
        impute_columns = list(reuse.impute_columns)
        indicator_columns = list(reuse.missing_indicator_columns)
        base_unknown_reals = [c for c in reuse.time_varying_unknown_reals if c not in indicator_columns]
    else:
        base_unknown_reals = candidate_unknown_reals(state, config)
        impute_columns = [c for c in base_unknown_reals if c != target]
        missing_fraction = state.loc[training, impute_columns].isna().mean()
        indicator_columns = sorted(
            f"{c}{INDICATOR_SUFFIX}"
            for c in impute_columns
            if missing_fraction[c] >= feats.missing_indicator_threshold
        )

    # Medians come from forward-filled training rows only, so held-out data can't leak in.
    filled = state.groupby("state", sort=False)[impute_columns].ffill()
    medians = filled.loc[training].median(numeric_only=True)
    unavailable = medians[medians.isna()].index.tolist()
    if unavailable:
        raise ValueError("No observed training values are available for: " + ", ".join(unavailable))

    spec = FeatureSpec(
        target=target,
        start_date=start_date.strftime("%Y-%m-%d"),
        training_cutoff=training_cutoff,
        dropped_correlated_columns=dropped,
        impute_columns=impute_columns,
        impute_medians={k: float(v) for k, v in medians.items()},
        missing_indicator_columns=indicator_columns,
        time_varying_unknown_reals=base_unknown_reals + indicator_columns,
        last_observed_date=state["date"].max().strftime("%Y-%m-%d"),
        aggregation=aggregation,
        target_cleaning=cleaning,
        holdout_months=holdout,
    )
    state = apply_imputation(state, impute_columns, spec.impute_medians, indicator_columns, target)
    logger.info(
        "Features fit | %d states | %d unknown reals | %d indicators | target=%s%s | training_cutoff=%d (holdout %d)",
        state["state"].nunique(),
        len(spec.time_varying_unknown_reals),
        len(indicator_columns),
        aggregation,
        " + cleaning" if cleaning else "",
        training_cutoff,
        holdout,
    )
    return state, spec


def transform_features(df: pd.DataFrame, spec: FeatureSpec, config: Config) -> pd.DataFrame:
    """Apply a previously fitted :class:`FeatureSpec` (incl. its target definition) to new data."""
    county = prepare_county_frame(df, config, spec.target_cleaning)
    state = aggregate_to_state(
        county.drop(columns=spec.dropped_correlated_columns, errors="ignore"), spec.target, spec.aggregation
    )
    state, _ = add_time_index(state, pd.Timestamp(spec.start_date))
    return apply_imputation(
        state,
        spec.impute_columns,
        spec.impute_medians,
        spec.missing_indicator_columns,
        spec.target,
    )


def load_processed_data(config: Config) -> pd.DataFrame:
    path = config.resolve(config.paths.processed_data)
    logger.info("Loading %s", path)
    return pd.read_csv(path, parse_dates=["date"], low_memory=False)
