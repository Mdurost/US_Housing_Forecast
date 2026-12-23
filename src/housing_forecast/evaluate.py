"""Score forecasts against persistence and seasonal-naive baselines over rolling forecast origins."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet

from housing_forecast.calibration import Calibration, apply_calibration, interval_coverage
from housing_forecast.config import Config
from housing_forecast.dataset import val_dataloader
from housing_forecast.features import LISTING_WEIGHT
from housing_forecast.modeling import resolve_accelerator
from housing_forecast.seasonal import SEASON_LENGTH, level_plus_season

logger = logging.getLogger(__name__)

MODEL_ROW = "TFT"
PERSISTENCE_ROW = "Persistence"
SEASONAL_ROW = "Seasonal naive (12-month)"
LEVEL_SEASON_ROW = "Level + season"


def forecast_metrics(
    forecast: torch.Tensor,
    actual: torch.Tensor,
    scales: torch.Tensor,
    valid_mask: torch.Tensor,
) -> dict[str, float]:
    """MASE (seasonal scale), MAE, RMSE, and MAPE (%) over valid horizon steps."""
    errors = forecast - actual
    absolute = errors.abs()
    return {
        "MASE": (absolute / scales)[valid_mask].mean().item(),
        "MAE": absolute[valid_mask].mean().item(),
        "RMSE": torch.sqrt(errors.square()[valid_mask].mean()).item(),
        "MAPE": (absolute[valid_mask] / actual[valid_mask].abs().clamp_min(1e-6)).mean().item() * 100,
    }


def interval_quantiles(config: Config) -> tuple[float, float]:
    """Lower/upper quantile of the central ``forecast.interval_coverage`` range, e.g. (0.1, 0.9)."""
    tail = (1 - config.forecast.interval_coverage) / 2
    return round(tail, 6), round(1 - tail, 6)


def quantile_position(model: TemporalFusionTransformer, q: float) -> int:
    return int(np.argmin([abs(mq - q) for mq in model.loss.quantiles]))


def predict_windows(
    model: TemporalFusionTransformer,
    frame: pd.DataFrame,
    first_idx: int,
    last_idx: int,
    config: Config,
    origins: list[int] | None = None,
) -> pd.DataFrame:
    """Forecast from every origin whose predicted months fall inside ``[first_idx, last_idx]``.

    Returns one row per state x origin x month with the raw interval and the actual value. Each
    origin only sees data up to and including ``origin_idx``.
    """
    horizon = config.dataset.max_prediction_length
    lower_q, upper_q = interval_quantiles(config)
    positions = {
        name: quantile_position(model, q) for name, q in (("lower", lower_q), ("median", 0.5), ("upper", upper_q))
    }
    actuals = frame.set_index(["state", "time_idx"])[model.dataset_parameters["target"]]
    trainer_options = {
        "accelerator": resolve_accelerator(config.trainer.accelerator),
        "logger": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }
    parts = []
    for origin in origins or range(first_idx - 1, last_idx):
        steps = min(horizon, last_idx - origin)
        dataset = TimeSeriesDataSet.from_parameters(
            model.dataset_parameters,
            frame[frame["time_idx"] <= origin + steps],
            predict=True,
            stop_randomization=True,
            min_prediction_length=steps,
            max_prediction_length=steps,
        )
        raw = model.predict(
            val_dataloader(dataset, config),
            mode="quantiles",
            return_index=True,
            trainer_kwargs=dict(trainer_options),  # predict() adds its callback to the dict it is given
        )
        output = raw.output.detach().cpu().numpy()  # (n_states, steps, n_quantiles)
        states = raw.index["state"].astype(str).to_numpy()
        if not (raw.index["time_idx"].to_numpy() == origin + 1).all():
            raise ValueError(f"Some states have no data for the months after time_idx {origin}.")
        part = pd.DataFrame({
            "state": np.repeat(states, steps),
            "origin_idx": origin,
            "time_idx": np.tile(np.arange(origin + 1, origin + steps + 1), len(states)),
        })
        for name, position in positions.items():
            part[name] = output[:, :steps, position].reshape(-1)
        parts.append(part)
    windows = pd.concat(parts, ignore_index=True)
    windows["horizon"] = windows["time_idx"] - windows["origin_idx"]
    windows["actual"] = actuals.reindex(pd.MultiIndex.from_frame(windows[["state", "time_idx"]])).to_numpy()
    return windows.dropna(subset=["actual"]).reset_index(drop=True)


def add_baselines(windows: pd.DataFrame, frame: pd.DataFrame, target: str) -> pd.DataFrame:
    """Add ``persistence`` (last value), ``seasonal`` (same month last year) and ``level_season`` forecasts."""
    history = frame.set_index(["state", "time_idx"])[target]
    out = windows.copy()

    def lookup(time_idx: pd.Series) -> np.ndarray:
        return history.reindex(pd.MultiIndex.from_arrays([out["state"], time_idx])).to_numpy()

    out["persistence"] = lookup(out["origin_idx"])
    out["seasonal"] = lookup(out["time_idx"] - SEASON_LENGTH)
    prices = np.log(frame.pivot(index="time_idx", columns="state", values=target).sort_index().ffill())
    forecasts = {
        origin: level_plus_season(prices.loc[:origin].to_numpy(), int(out["horizon"].max()))
        for origin in out["origin_idx"].unique()
    }
    columns = prices.columns.get_indexer(out["state"])
    out["level_season"] = [
        float(np.exp(forecasts[o][h - 1, c])) for o, h, c in zip(out["origin_idx"], out["horizon"], columns)
    ]
    if out[["persistence", "seasonal", "level_season"]].isna().any().any():
        raise ValueError("Baselines contain missing forecasts.")
    return out


def seasonal_scales(frame: pd.DataFrame, target: str, before_idx: int) -> pd.Series:
    """Per-state mean absolute 12-month difference, using only months before ``before_idx``."""
    history = frame.loc[frame["time_idx"] < before_idx].sort_values(["state", "time_idx"])
    scales = history.groupby("state")[target].apply(lambda v: v.diff(SEASON_LENGTH).abs().mean())
    if scales.isna().any() or (scales <= 0).any():
        raise ValueError("Every state must have a positive seasonal MASE scale.")
    return scales


def window_metrics(
    windows: pd.DataFrame, scales: pd.Series, calibration: Calibration | None = None, model_name: str = MODEL_ROW
) -> pd.DataFrame:
    """Metrics for the model and the baselines over identical forecasts. ``Coverage`` is the model's."""

    def tensor(values: pd.Series) -> torch.Tensor:
        return torch.from_numpy(values.to_numpy(copy=True))

    actual, scale = tensor(windows["actual"]), tensor(windows["state"].astype(str).map(scales))
    mask = torch.ones(len(windows), dtype=torch.bool)
    rows = [
        {"model": name, **forecast_metrics(tensor(windows[column]), actual, scale, mask), "Coverage": None}
        for name, column in (
            (model_name, "median"),
            (PERSISTENCE_ROW, "persistence"),
            (SEASONAL_ROW, "seasonal"),
            (LEVEL_SEASON_ROW, "level_season"),
        )
    ]
    rows[0]["Coverage"] = interval_coverage(apply_calibration(windows, calibration))
    metrics = pd.DataFrame(rows).astype({"Coverage": float})
    metrics.attrs["n"] = len(windows)
    return metrics


def national_weights(frame: pd.DataFrame, idx: int, weighting: str) -> pd.Series:
    """State weights as known in month ``idx``."""
    latest = frame.loc[frame["time_idx"] == idx].set_index("state")
    if weighting == "listings" and LISTING_WEIGHT in latest:
        return latest[LISTING_WEIGHT].astype(float)
    if weighting not in ("listings", "equal"):
        raise ValueError(f"Unknown national weighting {weighting!r}; expected 'listings' or 'equal'.")
    return pd.Series(1.0, index=latest.index)


def national_windows(windows: pd.DataFrame, frame: pd.DataFrame, weighting: str) -> pd.DataFrame:
    """National view of state windows, weighting states as known at each forecast's origin.

    Weights are fixed at the origin for forecast and actual alike, so a changing mix of listings
    isn't mistaken for a price change.
    """
    columns = ["actual", "lower", "median", "upper"]
    rows = []
    for (origin, time_idx, horizon), group in windows.groupby(["origin_idx", "time_idx", "horizon"]):
        weights = group["state"].astype(str).map(national_weights(frame, origin, weighting)).to_numpy()
        values = {c: float(np.average(group[c], weights=weights)) for c in columns}
        rows.append({"origin_idx": origin, "time_idx": time_idx, "horizon": horizon, **values})
    return pd.DataFrame(rows, columns=["origin_idx", "time_idx", "horizon", *columns])


def evaluate(
    model: TemporalFusionTransformer,
    frame: pd.DataFrame,
    target: str,
    config: Config,
    calibration: Calibration | None = None,
) -> pd.DataFrame:
    """Score a single forecast of the newest ``max_prediction_length`` months."""
    last = int(frame["time_idx"].max())
    first = last - config.dataset.max_prediction_length + 1
    windows = predict_windows(model, frame, first, last, config, origins=[first - 1])
    return window_metrics(
        add_baselines(windows, frame, target), seasonal_scales(frame, target, first), calibration
    )
