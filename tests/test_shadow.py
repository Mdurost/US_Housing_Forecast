"""Shadow forecasts sit beside the published ones and are scored only on months that have happened."""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm", reason="pip install -r experiments/requirements.txt")

from experiments.data import US, load_prices
from experiments.shadow import SHADOWED, run_shadow

from housing_forecast.cli import main

NOT_IN_MONTHLY_JOB = ("torch", "lightning", "pytorch_forecasting", "mlflow", "sklearn", "statsmodels", "streamlit")


def _predict(raw_panel, config, months_ago, tmp_path):
    """Publish and shadow a forecast as it would have been made ``months_ago``."""
    known = raw_panel[raw_panel["date"] <= raw_panel["date"].max() - pd.DateOffset(months=months_ago)]
    path = tmp_path / "processed.csv"
    known.to_csv(path, index=False)
    base = ["--set", f"project_root={tmp_path.as_posix()}", "--set", f"paths.processed_data={path.as_posix()}",
            "--set", "dataset.max_prediction_length=3", "--set", "tracking.enabled=false"]
    assert main([*base, "predict"]) == 0
    return run_shadow(known, config)


def test_shadow_is_saved_beside_the_published_forecast_and_scored_later(raw_panel, config, tmp_path):
    assert _predict(raw_panel, config, 2, tmp_path).empty  # nothing it predicts has happened yet
    directory = config.resolve(config.paths.output_dir) / "shadow"
    first = pd.read_csv(next(directory.glob("shadow_forecast_*.csv")), parse_dates=["date"])
    methods = [f"{name}_average" for name in SHADOWED]
    assert first["method"].unique().tolist() == methods
    assert (first.groupby("method").size() == (raw_panel["state"].nunique() + 1) * 3).all()
    for _, rows in first.groupby("method"):
        assert not np.allclose(rows["forecast"], rows["published_forecast"])
    backtest = pd.read_csv(next(directory.glob("shadow_backtest_*.csv")))
    assert {"level_season", *methods} <= set(backtest["method"])

    recipes = json.loads(next(directory.glob("shadow_methods_*.json")).read_text())
    assert list(recipes) == methods
    assert all(sum(part["weight"] for part in recipe["parts"]) == 1 for recipe in recipes.values())
    assert [p.get("algorithm") for r in recipes.values() for p in r["parts"]] == [None, None, None, "LightGBM"]

    scores = _predict(raw_panel, config, 0, tmp_path)
    scores = scores[scores["method"] == methods[0]].set_index(["area", "months_ahead"])
    assert len(list(directory.glob("shadow_forecast_*.csv"))) == 2
    assert scores.loc[("states", "all"), "n"] == raw_panel["state"].nunique() * 2  # 2 of its 3 months have passed
    assert set(scores.loc["us"].index) == {"all", 1, 2}

    actual = load_prices(raw_panel, config)[US]
    us = first[(first["method"] == methods[0]) & (first["state"] == US) & first["date"].isin(actual.index)]
    for column, error in (("forecast", "shadow_error"), ("published_forecast", "published_error")):
        expected = (us[column] / us["date"].map(actual) - 1).abs().mean() * 100
        assert scores.loc[("us", "all"), error] == pytest.approx(expected)


def test_shadow_needs_a_published_forecast(raw_panel, config):
    with pytest.raises(FileNotFoundError, match="predict"):
        run_shadow(raw_panel, config)


def test_shadow_runs_with_the_monthly_jobs_packages():
    blocked = "; ".join(f"sys.modules[{name!r}] = None" for name in NOT_IN_MONTHLY_JOB)
    code = f"import sys; {blocked}; from experiments.shadow import SHADOWED, METHODS; from housing_forecast.config " \
           "import load_config; [METHODS[n].build(load_config()) for n in SHADOWED]"
    subprocess.run([sys.executable, "-c", code], check=True)
