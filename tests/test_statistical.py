import json

import numpy as np
import pandas as pd
import pytest

from housing_forecast.accuracy import current_forecaster_id
from housing_forecast.api.store import ForecastStore
from housing_forecast.cli import main
from housing_forecast.provenance import is_publishable
from housing_forecast.seasonal import level_plus_season, seasonal_naive
from housing_forecast.statistical import half_widths, statistical_forecast

SEASON = 0.05 * np.sin(2 * np.pi * np.arange(12) / 12)


def _panel(log_price, months=84, states=("ca", "tx", "ny")):
    """County panel (one county per state) with ``log_price(state_index, month_index)``."""
    dates = pd.date_range("2018-01-01", periods=months, freq="MS")
    return pd.DataFrame([
        {"date": d, "county_fips": f"{s + 1:02d}001", "state": state, "median_listing_price": np.exp(log_price(s, t)),
         "active_listing_count": 100.0 * (s + 1)}
        for s, state in enumerate(states) for t, d in enumerate(dates)
    ])


def test_level_plus_season_recovers_a_seasonal_series():
    t = np.arange(60)
    series = np.stack([12 + SEASON[t % 12], 13 + 2 * SEASON[t % 12]], axis=1)
    expected = np.stack([12 + SEASON[(60 + np.arange(12)) % 12], 13 + 2 * SEASON[(60 + np.arange(12)) % 12]], axis=1)
    assert level_plus_season(series, 12, shrinkage=0.0) == pytest.approx(expected, abs=1e-9)
    # A jump in level carries over at once, unlike "same month last year".
    jumped = series.copy()
    jumped[-3:] += 0.2
    gap = level_plus_season(jumped, 1, shrinkage=0.0)[0] - seasonal_naive(jumped, 1)[0]
    assert (gap > 0.1).all()


def test_ranges_only_use_errors_known_at_the_forecast_date():
    rng = np.random.default_rng(0)
    errors = rng.normal(0, 0.03, (60, 3, 5))
    before = half_widths(errors, origin=40, window=24, coverage=0.8)
    changed = errors.copy()
    for h in range(1, 4):
        changed[40 - h + 1 :, h - 1] = 9.0  # only realized after month 40
    assert half_widths(changed, 40, 24, 0.8) == pytest.approx(before)
    assert (np.diff(before, axis=0) >= 0).all()
    assert half_widths(errors, origin=5, window=24, coverage=0.8) is None


def test_publishes_level_plus_season_when_it_wins(weighted_config):
    config = weighted_config
    rng = np.random.default_rng(1)
    walk = np.cumsum(rng.normal(0, 0.02, (84, 3)), axis=0)
    result = statistical_forecast(_panel(lambda s, t: 12 + walk[t, s] + SEASON[t % 12]), config)
    assert result.method == "level_season"
    mape = result.backtest["mape"]
    assert mape["level_season"] < mape["seasonal_naive"]
    state, national = result.forecast.state, result.forecast.national
    assert len(state) == 3 * 3 and len(national) == 3
    assert (state["q10"] < state["median_forecast"]).all() and (state["median_forecast"] < state["q90"]).all()
    first = state[state["date"] == state["date"].min()].set_index("state")["median_forecast"]
    assert national["median_forecast"].iloc[0] == pytest.approx((first["ca"] + 2 * first["tx"] + 3 * first["ny"]) / 6)
    assert result.backtest["state_coverage"] >= 0.7


def test_falls_back_to_same_month_last_year(weighted_config):
    config = weighted_config
    # Every year repeats exactly, with a pattern so different per state that sharing it hurts.
    pattern = np.random.default_rng(2).normal(0, 0.2, (12, 3))
    result = statistical_forecast(_panel(lambda s, t: 12 + pattern[t % 12, s]), config)
    assert result.method == "seasonal_naive"
    assert result.backtest["mape"]["seasonal_naive"] == pytest.approx(0, abs=1e-6)


def test_us_price_is_forecast_from_its_own_series(config):
    """The US median follows its own path, not the (here flat) average of the states."""
    rng = np.random.default_rng(3)
    walk = np.cumsum(rng.normal(0, 0.02, 84))
    panel = _panel(lambda s, t: 12 + SEASON[t % 12] + rng.normal(0, 0.01))
    month = panel["date"].dt.year * 12 + panel["date"].dt.month
    month -= month.min()
    panel["official_state_price"] = panel["median_listing_price"] * 0.9
    us = np.exp(11 + walk + SEASON[np.arange(84) % 12])
    panel["official_us_price"] = us[month]
    result = statistical_forecast(panel, config)

    assert result.national_history["median_listing_price"].tolist() == pytest.approx(us.tolist())
    method = level_plus_season if result.method == "level_season" else seasonal_naive
    expected = np.exp(method(np.log(us)[:, None], 3))[:, 0]
    assert result.forecast.national["median_forecast"].to_numpy() == pytest.approx(expected)
    state_errors, national_errors = result.backtest["mape"], result.backtest["national_mape"]
    assert national_errors["persistence"] != pytest.approx(state_errors["persistence"], rel=0.05)

    panel.loc[panel["date"] == "2020-01-01", "official_us_price"] = np.nan
    with pytest.raises(ValueError, match="official US price"):
        statistical_forecast(panel, config)


def test_only_models_that_passed_the_current_gate_are_published():
    decision = {"promote": True, "reason": "", "forced": False}
    assert not is_publishable({})
    assert not is_publishable({"holdout": {"decision": decision}})  # promoted by the old, optimistic gate
    assert is_publishable({"holdout": {"decision": decision, "backtest": {"passed": True}}})
    assert not is_publishable({"holdout": {"decision": {**decision, "promote": False}, "backtest": {"passed": False}}})


def test_predict_ignores_a_champion_from_the_old_gate(raw_panel, config, tmp_path):
    path = tmp_path / "processed.csv"
    raw_panel.to_csv(path, index=False)
    models = tmp_path / "models"
    models.mkdir()
    (models / "tft_housing.ckpt").write_bytes(b"never loaded")
    (models / "model_card.json").write_text(json.dumps({
        "mlflow_run_id": "old", "holdout": {"decision": {"promote": True}}
    }))
    args = ["--set", f"project_root={tmp_path.as_posix()}", "--set", f"paths.processed_data={path.as_posix()}",
            "--set", "tracking.enabled=false", "--set", "dataset.max_prediction_length=3",
            "--set", "statistical.min_history_months=24"]
    assert main([*args, "predict"]) == 0
    forecasts = tmp_path / "outputs" / "forecasts"
    metadata = json.loads((forecasts / "forecast_metadata_2022-06.json").read_text())
    assert metadata["forecaster"]["kind"] == "statistical" and metadata["model"] == {}
    assert len(pd.read_csv(forecasts / "state_forecast_2022-06.csv")) == 4 * 3
    # What the dashboard reads: the official US price, for the months the forecast used.
    assert metadata["national_weighting"] == "official"
    published = ForecastStore(config).national_history("2022-06", 12)
    official = raw_panel.groupby("date")["official_us_price"].first()
    assert published["median_listing_price"].tolist() == pytest.approx(official.tail(12).tolist())
    assert current_forecaster_id(forecasts, config) == f"statistical:{metadata['forecaster']['id']}"
