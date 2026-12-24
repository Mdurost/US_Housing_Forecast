"""Shadow forecasts: made every month next to the published one and scored as prices arrive.

The dashboard shows them only in a comparison below the published forecast.

    python -m experiments.shadow      # after `housing-forecast predict`, with the same --set options

The monthly job runs this with only requirements-publish.txt and experiments/requirements.txt installed.
It writes to <output_dir>/shadow/:
    shadow_forecast_<YYYY-MM>.csv   each shadow method's forecast beside the published one
    shadow_backtest_<YYYY-MM>.csv   average % error of every method at past dates, by market period
    shadow_methods_<YYYY-MM>.json   what each shadow forecast is averaged from, for the dashboard's labels
    shadow_scores.csv               average % error of both, on months that now have actual prices
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.data import US, load_features, load_prices
from experiments.methods import METHODS
from experiments.run import OWN_WEIGHT, score
from housing_forecast.config import Config, load_config
from housing_forecast.features import load_processed_data
from housing_forecast.statistical import LEVEL_SEASON, _methods

logger = logging.getLogger(__name__)

# Each is averaged with "level + season" (OWN_WEIGHT). The dashboard names them in METHOD_NAMES (dashboard/charts.py).
SHADOWED = ["fading_trend", "light_gbm_all"]
BACKTEST_COLUMNS = ["period", "method", "dates", "state_error", "us_error"]
SCORE_COLUMNS = ["method", "area", "months_ahead", "n", "shadow_error", "published_error"]


def _published(forecast_dir: Path, tag: str) -> pd.Series:
    """The published median forecast by (state, date), with the US as state "us"."""
    state_path = forecast_dir / f"state_forecast_{tag}.csv"
    if not state_path.is_file():
        raise FileNotFoundError(f"No published forecast for {tag} in {forecast_dir}; run `housing-forecast predict` first.")
    national = pd.read_csv(forecast_dir / f"national_forecast_{tag}.csv", parse_dates=["date"]).assign(state=US)
    both = pd.concat([pd.read_csv(state_path, parse_dates=["date"]), national])
    return both.set_index(["state", "date"])["median_forecast"]


def shadow_forecast(raw: pd.DataFrame, prices: pd.DataFrame, config: Config) -> pd.DataFrame:
    """The next 12 months for every shadow method, state and the US."""
    horizon = config.dataset.max_prediction_length
    published = _methods(config)[LEVEL_SEASON]
    log_prices = np.log(prices.to_numpy())
    # States and US separately, as in the published forecast.
    apart = [log_prices[:, :-1], log_prices[:, -1:]]
    base = np.hstack([published(block, horizon) for block in apart])
    dates = pd.date_range(prices.index[-1], periods=horizon + 1, freq="MS", name="date")[1:]
    parts = []
    for name in SHADOWED:
        method = METHODS[name]
        forecast = method.build(config)
        extra = [load_features(raw, config, method.features)[0]] if method.features else []
        own = np.hstack([forecast(block, horizon, *extra) for block in ([log_prices] if method.pooled else apart)])
        averaged = np.exp(OWN_WEIGHT * own + (1 - OWN_WEIGHT) * base)
        table = pd.DataFrame(averaged, index=dates, columns=prices.columns.rename("state"))
        parts.append(table.unstack().rename("forecast").reset_index().assign(method=f"{name}_average"))
    return pd.concat(parts, ignore_index=True)


def recipes() -> dict[str, dict[str, Any]]:
    """The forecasts averaged into each shadow method, with their weights and any machine learning used."""
    out = {}
    for name in SHADOWED:
        method = METHODS[name]
        own: dict[str, Any] = {"id": name, "weight": OWN_WEIGHT}
        if method.algorithm:
            own["algorithm"] = method.algorithm
        out[f"{name}_average"] = {"parts": [{"id": LEVEL_SEASON, "weight": 1 - OWN_WEIGHT}, own]}
    return out


def score_shadow(directory: Path, prices: pd.DataFrame) -> pd.DataFrame:
    """Average % error of shadow and published forecasts on the same months, overall and by months ahead."""
    parts = []
    for path in sorted(directory.glob("shadow_forecast_*.csv")):
        made = pd.Timestamp(path.stem[-7:] + "-01")
        frame = pd.read_csv(path, parse_dates=["date"])
        frame["months_ahead"] = (frame["date"].dt.year - made.year) * 12 + frame["date"].dt.month - made.month
        parts.append(frame)
    actual = prices.rename_axis(columns="state").unstack().rename("actual").reset_index()
    scored = pd.concat(parts).merge(actual, on=["state", "date"]) if parts else pd.DataFrame()
    if scored.empty:
        return pd.DataFrame(columns=SCORE_COLUMNS)
    scored["area"] = np.where(scored["state"] == US, "us", "states")
    scored["shadow_error"] = (scored["forecast"] / scored["actual"] - 1).abs() * 100
    scored["published_error"] = (scored["published_forecast"] / scored["actual"] - 1).abs() * 100
    summary = [
        frame.groupby(["method", "area", "months_ahead"], as_index=False).agg(
            n=("actual", "size"), shadow_error=("shadow_error", "mean"), published_error=("published_error", "mean")
        )
        for frame in (scored.assign(months_ahead="all"), scored)
    ]
    return pd.concat(summary, ignore_index=True)[SCORE_COLUMNS]


def run_shadow(raw: pd.DataFrame, config: Config) -> pd.DataFrame:
    """Save this month's shadow forecasts and past-date test, and return the updated scores."""
    prices = load_prices(raw, config)
    tag = f"{prices.index[-1]:%Y-%m}"
    output_dir = config.resolve(config.paths.output_dir)
    published = _published(output_dir / "forecasts", tag)
    table = shadow_forecast(raw, prices, config)
    keys = pd.MultiIndex.from_frame(table[["state", "date"]])
    table["published_forecast"] = published.reindex(keys).to_numpy()
    if table["published_forecast"].isna().any():
        raise ValueError(f"The published forecast for {tag} doesn't cover the same states and months.")
    backtest = score(raw, config, SHADOWED)[BACKTEST_COLUMNS]

    directory = output_dir / "shadow"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / f"shadow_methods_{tag}.json").write_text(json.dumps(recipes(), indent=2) + "\n", encoding="utf-8")
    columns = ["method", "state", "date", "forecast", "published_forecast"]
    table[columns].round({"forecast": 2, "published_forecast": 2}).to_csv(directory / f"shadow_forecast_{tag}.csv", index=False)
    backtest.round(2).to_csv(directory / f"shadow_backtest_{tag}.csv", index=False)
    scores = score_shadow(directory, prices)
    scores.round(4).to_csv(directory / "shadow_scores.csv", index=False)
    logger.info("Shadow forecasts for data through %s written to %s", tag, directory)
    overall = scores[scores["months_ahead"] == "all"]
    logger.info("%s", overall.to_string(index=False) if len(overall) else "No actual prices to score them against yet.")
    return scores


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.shadow", description=__doc__.split("\n")[0])
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config value (repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    config = load_config(None, args.overrides)
    run_shadow(load_processed_data(config), config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
