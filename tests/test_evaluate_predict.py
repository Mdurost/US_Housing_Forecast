import dataclasses

import numpy as np
import pandas as pd
import pytest
import torch

from housing_forecast.calibration import (
    Calibration,
    apply_calibration,
    conformal_quantile,
    fit_calibration,
    interval_coverage,
)
from housing_forecast.evaluate import (
    add_baselines,
    forecast_metrics,
    national_windows,
    seasonal_scales,
    window_metrics,
)
from housing_forecast.features import fit_features
from housing_forecast.predict import anchor_national, build_future_frame
from housing_forecast.seasonal import level_plus_season
from housing_forecast.tables import Forecast


def test_forecast_metrics_respects_mask():
    forecast = torch.tensor([[110.0, 999.0]])
    actual = torch.tensor([[100.0, 100.0]])
    scales = torch.tensor([[5.0]])
    mask = torch.tensor([[True, False]])
    metrics = forecast_metrics(forecast, actual, scales, mask)
    assert metrics == pytest.approx({"MASE": 2.0, "MAE": 10.0, "RMSE": 10.0, "MAPE": 10.0})


@pytest.fixture
def frame():
    idx = np.arange(30)
    return pd.DataFrame({
        "state": ["ca"] * 30 + ["tx"] * 30,
        "time_idx": np.concatenate([idx, idx]),
        "median_listing_price": np.concatenate([100.0 + idx, 200.0 + 2 * idx]),
        "listing_weight": [100.0] * 30 + [300.0] * 30,
    })


def test_baselines_scales_and_metrics(frame, config):
    windows = pd.DataFrame({
        "state": ["ca", "ca", "tx"], "origin_idx": [23, 23, 23], "time_idx": [24, 25, 24], "horizon": [1, 2, 1],
        "actual": [124.0, 125.0, 248.0], "lower": [120.0, 130.0, 240.0], "median": [125.0, 126.0, 250.0],
        "upper": [130.0, 140.0, 260.0],
    })
    with_baselines = add_baselines(windows, frame, "median_listing_price", config)
    assert with_baselines["persistence"].tolist() == [123.0, 123.0, 246.0]
    assert with_baselines["seasonal"].tolist() == [112.0, 113.0, 224.0]
    scales = seasonal_scales(frame, "median_listing_price", before_idx=24)
    assert scales.to_dict() == {"ca": 12.0, "tx": 24.0}  # data after the window start is excluded

    metrics = window_metrics(with_baselines, scales)
    assert metrics["model"].tolist() == ["TFT", "Persistence", "Seasonal naive (12-month)", "Level + season"]
    tft = metrics.iloc[0]
    assert tft["MAE"] == pytest.approx((1 + 1 + 2) / 3)
    assert tft["MASE"] == pytest.approx((1 / 12 + 1 / 12 + 2 / 24) / 3)
    assert tft["Coverage"] == pytest.approx(2 / 3, abs=1e-4)  # 125 is below the [130, 140] interval
    assert pd.isna(metrics.iloc[1]["Coverage"])


def test_level_season_baseline_follows_the_published_settings(frame, config):
    windows = pd.DataFrame({"state": ["ca"], "origin_idx": [23], "time_idx": [24], "horizon": [1]})
    settings = dataclasses.replace(config.statistical, level_months=1, seasonal_shrinkage=0.0)
    changed = dataclasses.replace(config, statistical=settings)
    history = np.log(frame.pivot(index="time_idx", columns="state", values="median_listing_price").loc[:23])
    expected = np.exp(level_plus_season(history.to_numpy(), 1, 1, 0.0)[0, 0])
    result = add_baselines(windows, frame, "median_listing_price", changed)["level_season"].iloc[0]
    assert result == pytest.approx(expected)
    default = add_baselines(windows, frame, "median_listing_price", config)["level_season"].iloc[0]
    assert result != pytest.approx(default)


def test_national_model_forecast_starts_from_the_official_us_price(config):
    last = pd.Timestamp("2026-01-01")
    frame = pd.DataFrame({"state": ["ca", "tx"], "time_idx": 5, "price": [800.0, 400.0], "listing_weight": [1.0, 3.0]})
    national = pd.DataFrame({"date": [pd.Timestamp("2026-02-01")], "q10": [450.0], "median_forecast": [550.0], "q90": [600.0]})
    result = anchor_national(Forecast(pd.DataFrame(), national, last), frame, "price", pd.Series({last: 400.0}), config)
    # States average 500 and are forecast to rise 10%; so does the US price of 400.
    assert result.national[["q10", "median_forecast", "q90"]].iloc[0].tolist() == pytest.approx([360, 440, 480])


def test_national_windows_are_listing_weighted(frame):
    windows = pd.DataFrame({
        "state": ["ca", "tx"], "origin_idx": [23, 23], "time_idx": [24, 24], "horizon": [1, 1],
        "actual": [100.0, 200.0], "lower": [90.0, 180.0], "median": [100.0, 200.0], "upper": [110.0, 220.0],
    })
    weighted = national_windows(windows, frame, "listings").iloc[0]
    assert weighted["actual"] == pytest.approx((100 * 100 + 200 * 300) / 400)
    assert national_windows(windows, frame, "equal").iloc[0]["actual"] == pytest.approx(150.0)


def test_conformal_quantile_finite_sample():
    scores = np.arange(1, 10, dtype=float)  # n=9
    assert conformal_quantile(scores, 0.8) == 8.0  # ceil(10*0.8)=8th smallest
    assert conformal_quantile(scores, 0.99) == 9.0  # capped at the max
    assert conformal_quantile(np.array([]), 0.8) == 0.0


def test_calibration_restores_coverage():
    rng = np.random.default_rng(0)
    n, horizon = 400, 3
    h = np.tile(np.arange(1, horizon + 1), n)
    actual = 300_000 * np.exp(rng.normal(0, 0.05 * h))
    median = np.full_like(actual, 300_000.0)
    # Raw interval is far too narrow: about 30% coverage instead of 80%.
    frame = pd.DataFrame({"horizon": h, "actual": actual, "median": median,
                          "lower": median * np.exp(-0.02 * h), "upper": median * np.exp(0.02 * h)})
    calibration = fit_calibration(frame, frame.iloc[:0], 0.8, horizon)
    assert interval_coverage(frame) < 0.45
    assert calibration.validation["state_calibrated"] >= 0.8
    assert calibration.state_adjust == sorted(calibration.state_adjust)  # never narrower further out

    fresh = frame.assign(actual=300_000 * np.exp(rng.normal(0, 0.05 * h)))
    assert 0.72 <= interval_coverage(apply_calibration(fresh, calibration)) <= 0.9


def test_apply_calibration_keeps_median_inside(tmp_path):
    calibration = Calibration(coverage=0.8, state_adjust=[-5.0], national_adjust=[0.0], state_n=[1], national_n=0)
    frame = pd.DataFrame({"horizon": [1], "actual": [1.0], "lower": [90.0], "median": [100.0], "upper": [110.0]})
    out = apply_calibration(frame, calibration)
    assert out.loc[0, "lower"] == 100.0 and out.loc[0, "upper"] == 100.0
    calibration.save(tmp_path / "c.json")
    assert Calibration.load(tmp_path / "c.json") == calibration
    assert Calibration.load(tmp_path / "missing.json") is None


def test_build_future_frame_extends_each_state(raw_panel, config):
    frame, spec = fit_features(raw_panel, config)
    data = build_future_frame(frame, spec, encoder_length=12, horizon=3)
    last = frame["time_idx"].max()
    future = data[data["time_idx"] > last]
    assert len(future) == frame["state"].nunique() * 3
    assert sorted(future["time_idx"].unique()) == [last + 1, last + 2, last + 3]
    first_future = future.sort_values("time_idx").iloc[0]
    assert first_future["month"] == str((frame["date"].max() + pd.DateOffset(months=1)).month)
