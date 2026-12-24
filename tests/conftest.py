from __future__ import annotations

import dataclasses
import json
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np
import pandas as pd
import pytest

from housing_forecast.config import load_config

STATES = ["ca", "tx", "fl", "ny"]
COUNTIES_PER_STATE = 3
N_MONTHS = 60


@pytest.fixture
def raw_panel() -> pd.DataFrame:
    """Synthetic county x month panel shaped like data/processed/processed_data_pre_model.csv."""
    rng = np.random.default_rng(0)
    dates = pd.date_range("2017-07-01", periods=N_MONTHS, freq="MS")
    rows = []
    for s_idx, state in enumerate(STATES):
        for c in range(COUNTIES_PER_STATE):
            fips = f"{s_idx + 1:02d}{c + 1:03d}"
            base = 250_000 + 50_000 * s_idx + 10_000 * c
            for t, date in enumerate(dates):
                season = 1 + 0.03 * np.sin(2 * np.pi * date.month / 12)
                price = base * (1 + 0.004 * t) * season + rng.normal(0, 2_000)
                listings = 500 + 20 * c + rng.normal(0, 25)
                rows.append(
                    {
                        "date": date,
                        "county_fips": fips,
                        "median_listing_price": price,
                        "median_listing_price_mm": 0.01,
                        "active_listing_count": listings,
                        "total_listing_count": listings * 1.2 + rng.normal(0, 1),
                        "median_days_on_market": 40 + rng.normal(0, 5),
                        # Missing for early months so imputation indicators are produced.
                        "hotness_score": np.nan if t < 12 else 50 + rng.normal(0, 5),
                        "quality_flag": 0,
                        "cbsa_code": 10000 + s_idx,
                        "cbsa_title": f"Metro {state}",
                        "city": f"County {c}",
                        "state": state,
                        "U.S. 30 year FRM": 4 + 0.02 * t,
                        "unemployment_rate": 4 + rng.normal(0, 0.2),
                    }
                )
    panel = pd.DataFrame(rows)
    # Realtor.com's own medians sit below the average of county medians.
    prices = panel["median_listing_price"]
    panel["official_state_price"] = prices.groupby([panel["state"], panel["date"]]).transform("median") * 0.9
    panel["official_us_price"] = prices.groupby(panel["date"]).transform("median") * 0.8
    return panel


@pytest.fixture
def weighted_config(config):
    """State prices averaged from counties, as in forecasts made before official prices were used."""
    return dataclasses.replace(config, features=dataclasses.replace(config.features, aggregation="listing_weighted"))


@pytest.fixture
def config(tmp_path: Path):
    """Small, fast configuration writing every artifact under ``tmp_path``."""
    overrides = [
        f"project_root={tmp_path.as_posix()}",
        "dataset.max_encoder_length=12",
        "dataset.min_encoder_length=6",
        "dataset.max_prediction_length=3",
        "dataset.batch_size=16",
        "model.hidden_size=8",
        "model.hidden_continuous_size=4",
        "trainer.accelerator=cpu",
        "trainer.max_epochs=1",
        "trainer.limit_train_batches=2",
        "tracking.enabled=false",
    ]
    return load_config(None, overrides)


@pytest.fixture
def outputs(config):
    forecasts = config.resolve(config.paths.output_dir) / "forecasts"
    forecasts.mkdir(parents=True)
    dates = pd.date_range("2026-08-01", periods=2, freq="MS")
    for tag in ("2026-06", "2026-07"):
        pd.DataFrame(
            {"state": ["ca", "ca", "tx", "tx"], "date": list(dates) * 2,
             "q10": [1.0, 2.0, 3.0, 4.0], "median_forecast": [1.5, 2.5, 3.5, 4.5], "q90": [2.0, 3.0, 4.0, 5.0]}
        ).to_csv(forecasts / f"state_forecast_{tag}.csv", index=False)
        pd.DataFrame(
            {"date": dates, "q10": [2.0, 3.0], "median_forecast": [2.5, 3.5], "q90": [3.0, 4.0]}
        ).to_csv(forecasts / f"national_forecast_{tag}.csv", index=False)
    # Only the newest forecast has saved history (older ones predate it).
    months = pd.date_range("2024-08-01", "2026-07-01", freq="MS")
    pd.DataFrame({
        "state": ["ca"] * len(months) + ["tx"] * len(months),
        "date": list(months) * 2,
        "median_listing_price": [1.0 + 0.01 * i for i in range(len(months))]
        + [3.0 + 0.01 * i for i in range(len(months))],
    }).to_csv(forecasts / "state_history_2026-07.csv", index=False)
    (forecasts / "forecast_metadata_2026-07.json").write_text(json.dumps({
        "forecast_month": "2026-07", "generated_at": "2026-08-15T06:00:00Z",
        "model": {"registered_version": "3", "mlflow_run_id": "abc"},
    }))
    # Other methods' forecasts, saved with the newest forecast only.
    shadow = config.resolve(config.paths.output_dir) / "shadow"
    shadow.mkdir()
    methods = {"fading_trend_average": 0.1, "light_gbm_all_average": 0.2}
    published = {"ca": [1.5, 2.5], "tx": [3.5, 4.5], "us": [2.5, 3.5]}
    pd.DataFrame([
        {"method": method, "state": state, "date": date, "forecast": value + extra, "published_forecast": value}
        for method, extra in methods.items() for state, values in published.items() for date, value in zip(dates, values)
    ]).to_csv(shadow / "shadow_forecast_2026-07.csv", index=False)
    pd.DataFrame([
        {"period": period, "method": method, "dates": 36, "state_error": error, "us_error": error / 2}
        for period, error in (("Boom", 6.0), ("Recent", 2.0)) for method in ("level_season", *methods)
    ]).to_csv(shadow / "shadow_backtest_2026-07.csv", index=False)
    # Deliberately not today's recipe, so tests can tell that the saved one is used.
    (shadow / "shadow_methods_2026-07.json").write_text(json.dumps({"light_gbm_all_average": {"parts": [
        {"id": "level_season", "weight": 0.75},
        {"id": "light_gbm_all", "weight": 0.25, "algorithm": "LightGBM"},
    ]}}))
    evaluation = config.resolve(config.paths.output_dir) / "evaluation"
    evaluation.mkdir(parents=True)
    (evaluation / "promotion_2026-07.json").write_text(json.dumps({"decision": {"promote": True}}))
    validation = config.resolve(config.paths.output_dir) / "validation"
    validation.mkdir(parents=True)
    checks = [{"name": "unique_county_month", "severity": "error", "passed": False, "detail": "2 duplicates"},
              {"name": "missingness_increase", "severity": "warning", "passed": False, "detail": "rose"}]
    (validation / "validation_2026-07.json").write_text(json.dumps(
        {"status": "failed", "data_end_date": "2026-07-01", "errors": 1, "warnings": 1, "checks": checks}
    ))
    accuracy = config.resolve(config.paths.output_dir) / "accuracy"
    accuracy.mkdir(parents=True)
    metrics = {"n": 4, "mape": 2.1, "bias_pct": 0.5, "interval_coverage": 0.75}
    (accuracy / "accuracy_summary.json").write_text(json.dumps({
        "status": "ok", "actuals_through": "2026-07-01", "overall": metrics, "recent": metrics,
        "by_forecast_month": {"2026-06": metrics}, "by_horizon": {"1": metrics}, "alerts": [],
    }))
    pd.DataFrame({"forecast_month": ["2026-06"], "state": ["ca"], "date": ["2026-07-01"], "horizon": [1],
                  "actual": [1.4], "median_forecast": [1.5]}).to_csv(accuracy / "forecast_accuracy.csv", index=False)
    card = config.resolve(config.paths.model_card)
    card.parent.mkdir(parents=True)
    card.write_text(json.dumps({"mlflow_run_id": "abc", "registered_version": "3", "config": {"x": 1}}))
    return config
