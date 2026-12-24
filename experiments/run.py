"""Score experimental methods against the published one on the same past forecast dates.

    python -m experiments.run                       # every method (a few minutes)
    python -m experiments.run --only fading_trend   # one or more methods

Reads the processed dataset and writes outputs/experiments/scores_<YYYY-MM>.csv. Published files and
models are never touched.
"""

from __future__ import annotations

import argparse
import logging

import numpy as np
import pandas as pd

from experiments.data import load_features, load_prices
from experiments.methods import METHODS, Method
from housing_forecast.config import Config, load_config
from housing_forecast.features import load_processed_data
from housing_forecast.statistical import LABELS, LEVEL_SEASON, _mape, _methods, replay

logger = logging.getLogger(__name__)

OWN_WEIGHT = 0.5  # a method's share when averaged with "level + season"
BOOM_END = pd.Timestamp("2022-12-01")  # last forecast date counted as the price boom


def periods(dates: pd.DatetimeIndex, recent: int) -> dict[str, np.ndarray]:
    """Forecast dates by market. ``Recent`` holds the dates the published accuracy figures use."""
    is_recent = np.arange(len(dates)) >= len(dates) - recent
    boom = (dates <= BOOM_END) & ~is_recent
    groups = {"All": np.full(len(dates), True), "Boom": boom, "Slowdown": ~boom & ~is_recent, "Recent": is_recent}
    return {name: mask for name, mask in groups.items() if mask.any()}


def replay_errors(
    method: Method, log_prices: np.ndarray, config: Config, extra: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Log errors (actual - forecast) for states and US: date x months ahead x series."""
    horizon, first = config.dataset.max_prediction_length, config.statistical.min_history_months - 1
    build = method.build(config)

    def forecast(known: np.ndarray, horizon: int) -> np.ndarray:
        return build(known, horizon) if extra is None else build(known, horizon, extra[: len(known)])

    def errors(prices: np.ndarray) -> np.ndarray:
        return replay(forecast, prices, np.ones_like(prices), horizon, first).state[first:-1]

    if method.pooled:
        both = errors(log_prices)
        return both[..., :-1], both[..., -1:]
    return errors(log_prices[:, :-1]), errors(log_prices[:, -1:])


def score(raw: pd.DataFrame, config: Config, only: list[str] | None = None) -> pd.DataFrame:
    """One row per method and period. Errors are average % errors; positive bias = forecasts too high."""
    prices = load_prices(raw, config)
    log_prices = np.log(prices.to_numpy())
    dates = prices.index[config.statistical.min_history_months - 1 : -1]
    current = {name: Method(LABELS[name], lambda _, f=f: f) for name, f in _methods(config).items()}
    chosen = {name: METHODS[name] for name in only or METHODS}

    labels, errors = {}, {}
    for name, method in {**current, **chosen}.items():
        logger.info("Replaying %s at %d dates", method.label, len(dates))
        extra = load_features(raw, config, method.features)[0] if method.features else None
        labels[name], errors[name] = method.label, replay_errors(method, log_prices, config, extra)
    for name, method in chosen.items():
        # Averaging log errors is the same as averaging the two log forecasts.
        labels[f"{name}_average"] = f"Average: {method.label} and published"
        errors[f"{name}_average"] = tuple(
            OWN_WEIGHT * a + (1 - OWN_WEIGHT) * b for a, b in zip(errors[name], errors[LEVEL_SEASON])
        )

    by_date = {name: _mape(e[0], axis=(1, 2)) for name, e in errors.items()}
    rows = []
    for period, mask in periods(dates, config.statistical.evaluation_origins).items():
        for name, (state_errors, us_errors) in errors.items():
            rows.append({
                "period": period,
                "method": name,
                "label": labels[name],
                "dates": int(mask.sum()),
                "state_error": _mape(state_errors[mask]),
                "state_error_last_month": _mape(state_errors[mask][:, -1]),
                "state_bias": float(np.nanmean(np.exp(-state_errors[mask]) - 1) * 100),
                "us_error": _mape(us_errors[mask]),
                "dates_better_than_published": int((by_date[name] < by_date[LEVEL_SEASON])[mask].sum()),
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m experiments.run", description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=sorted(METHODS), help="Methods to score (default: all)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="Override a config value (repeatable)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    config = load_config(None, args.overrides)
    raw = load_processed_data(config)
    scores = score(raw, config, args.only)

    output = config.resolve(config.paths.output_dir) / "experiments" / f"scores_{raw['date'].max():%Y-%m}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    scores.round(4).to_csv(output, index=False)
    columns = {"label": "Method", "state_error": "States %", "state_error_last_month": "Last month %",
               "state_bias": "Bias %", "us_error": "US %", "dates_better_than_published": "Dates better"}
    for period, group in scores.groupby("period", sort=False):
        print(f"\n{period}: {group['dates'].iloc[0]} forecast dates")
        print(group.sort_values("state_error")[list(columns)].rename(columns=columns).round(2).to_string(index=False))
    print(f"\nSaved to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
