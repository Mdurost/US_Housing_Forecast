"""Generate 12-month state and national forecasts from a trained model."""

from __future__ import annotations

import logging
from dataclasses import replace

import numpy as np
import pandas as pd
from pytorch_forecasting import TemporalFusionTransformer

from housing_forecast.calibration import Calibration, apply_calibration
from housing_forecast.config import Config
from housing_forecast.evaluate import quantile_position
from housing_forecast.features import FeatureSpec, holiday_month_flags, time_index
from housing_forecast.modeling import resolve_accelerator
from housing_forecast.tables import Forecast, interval_quantiles, national_weights, quantile_column

logger = logging.getLogger(__name__)


def build_future_frame(
    frame: pd.DataFrame, spec: FeatureSpec, encoder_length: int, horizon: int
) -> pd.DataFrame:
    """Encoder history plus ``horizon`` future months per state.

    Unknown covariates are carried forward from each state's last observed month; calendar
    features (``month``, ``is_holiday``, ``time_idx``) are computed for the future dates.
    """
    start_date = pd.Timestamp(spec.start_date)
    last_idx = frame["time_idx"].max()
    encoder = frame[frame["time_idx"] > last_idx - encoder_length].copy()
    last_known = frame[frame["time_idx"] == last_idx]

    decoder_frames = []
    for step in range(1, horizon + 1):
        future = last_known.copy()
        future["date"] = future["date"] + pd.DateOffset(months=step)
        decoder_frames.append(future)
    decoder = pd.concat(decoder_frames, ignore_index=True)
    decoder["time_idx"] = time_index(decoder["date"], start_date)
    decoder["year"] = decoder["date"].dt.year
    decoder["month"] = decoder["date"].dt.month.astype(str)
    decoder["is_holiday"] = holiday_month_flags(decoder["date"]).to_numpy()
    return pd.concat([encoder, decoder], ignore_index=True)


def _calibrate(frame: pd.DataFrame, config: Config, calibration: Calibration | None, national: bool) -> pd.DataFrame:
    """Widen the reported central interval; other quantiles are left as the model produced them."""
    lower, upper = (quantile_column(q) for q in interval_quantiles(config))
    if calibration is None or not {lower, upper, "median_forecast"} <= set(frame.columns):
        return frame
    names = {lower: "lower", upper: "upper", "median_forecast": "median"}
    return apply_calibration(frame.rename(columns=names), calibration, national).rename(
        columns={v: k for k, v in names.items()}
    )


def assemble_forecast(
    state: pd.DataFrame,
    weights: pd.Series,
    last_date: pd.Timestamp,
    config: Config,
    calibration: Calibration | None = None,
) -> Forecast:
    """Turn raw state quantiles (``state``, ``horizon``, one column per quantile) into the published tables.

    The national figure weights states by ``weights`` and has its own interval calibration.
    """
    values = [c for c in state.columns if c not in ("state", "horizon")]
    missing = set(state["state"]) - set(weights.index)
    if missing:
        raise ValueError(f"No national weights for states {sorted(missing)}.")
    weighted = state[values].mul(state["state"].map(weights), axis=0).assign(horizon=state["horizon"])
    national = weighted.groupby("horizon")[values].sum().div(weights[state["state"].unique()].sum()).reset_index()

    def finish(frame: pd.DataFrame, is_national: bool) -> pd.DataFrame:
        frame = _calibrate(frame, config, calibration, is_national)
        frame["date"] = [last_date + pd.DateOffset(months=int(h)) for h in frame["horizon"]]
        keys = ["date"] if is_national else ["state", "date"]
        return frame[[*keys, *values]].sort_values(keys).reset_index(drop=True)

    return Forecast(state=finish(state.copy(), False), national=finish(national, True), last_observed_date=last_date)


def anchor_national(
    result: Forecast, frame: pd.DataFrame, target: str, us_prices: pd.Series, config: Config
) -> Forecast:
    """Rescale the averaged-states forecast to start from the official US median.

    The model only forecasts states, and an average of state medians sits above the US median.
    """
    last = int(frame["time_idx"].max())
    weights = national_weights(frame, last, config.forecast.national_weighting)
    prices = frame.loc[frame["time_idx"] == last].set_index("state")[target]
    factor = float(us_prices.loc[result.last_observed_date]) * weights.sum() / float((prices * weights).sum())
    values = result.national.columns.difference(["date"])
    national = result.national.copy()
    national[values] *= factor
    return replace(result, national=national)


def forecast(
    model: TemporalFusionTransformer,
    frame: pd.DataFrame,
    spec: FeatureSpec,
    config: Config,
    calibration: Calibration | None = None,
) -> Forecast:
    horizon = config.dataset.max_prediction_length
    data = build_future_frame(frame, spec, config.dataset.max_encoder_length, horizon)
    raw = model.predict(
        data,
        mode="raw",
        return_index=True,
        trainer_kwargs={"accelerator": resolve_accelerator(config.trainer.accelerator), "logger": False},
    )
    predictions = raw.output.prediction.cpu().numpy()  # (n_states, horizon, n_quantiles)
    if raw.index is None or "state" not in raw.index.columns:
        raise ValueError("Prediction index does not include state labels.")
    states = raw.index["state"].astype(str).to_numpy()
    if len(states) != predictions.shape[0]:
        raise ValueError(f"State count ({len(states)}) != prediction rows ({predictions.shape[0]}).")

    state = pd.DataFrame({"state": np.repeat(states, horizon), "horizon": np.tile(np.arange(1, horizon + 1), len(states))})
    for q in config.forecast.quantiles_to_report:
        state[quantile_column(q)] = predictions[:, :, quantile_position(model, q)].reshape(-1)

    weights = national_weights(frame, int(frame["time_idx"].max()), config.forecast.national_weighting)
    result = assemble_forecast(state, weights, frame["date"].max(), config, calibration)
    logger.info("Forecast %d states for the %d months after %s", len(states), horizon,
                result.last_observed_date.strftime("%b %Y"))
    return result
