import dataclasses

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("lightgbm", reason="pip install -r experiments/requirements.txt")

from experiments.data import ECONOMY, MARKET, load_features
from experiments.methods import METHODS
from experiments.run import score

from housing_forecast.seasonal import level_plus_season
from housing_forecast.statistical import statistical_forecast


@pytest.fixture
def short_config(config):
    """Few forecast dates, so LightGBM is refit only a handful of times."""
    settings = dataclasses.replace(config.statistical, min_history_months=40, evaluation_origins=6)
    return dataclasses.replace(config, statistical=settings)


def test_scores_match_the_published_accuracy_figures(raw_panel, short_config):
    scores = score(raw_panel, short_config).set_index(["period", "method"])
    published = statistical_forecast(raw_panel, short_config).backtest
    for name, expected in published["mape"].items():
        assert scores.loc[("Recent", name), "state_error"] == pytest.approx(expected, abs=1e-4)
        assert scores.loc[("Recent", name), "us_error"] == pytest.approx(published["national_mape"][name], abs=1e-4)
    recent = scores.loc["Recent"]
    assert (recent["dates"] == 6).all()
    assert set(METHODS) | {f"{name}_average" for name in METHODS} <= set(recent.index)
    assert recent.notna().all().all()


def test_methods_carry_growth_forward(config):
    growing = 12 + 0.01 * np.arange(60)[:, None] + np.array([0.0, 0.3, 0.6])
    published = level_plus_season(growing, 12)
    for name, method in METHODS.items():
        forecast = method.build(config)(growing, 12)
        assert forecast.shape == (12, 3), name
        assert (forecast[-1] > published[-1] + 0.03).all(), name


def test_features_only_use_what_was_out_at_the_time(raw_panel, config):
    before, names = load_features(raw_panel, config, (MARKET, ECONOMY))
    months = sorted(raw_panel.loc[raw_panel["date"] >= config.features.min_date, "date"].unique())
    cut = 30
    changed = raw_panel.copy()
    later = changed["date"] > pd.Timestamp(months[cut])
    changed.loc[later, ["active_listing_count", "hotness_score", "unemployment_rate", "U.S. 30 year FRM"]] *= 3
    # Unemployment for a month is only used from the month after.
    changed.loc[changed["date"] == pd.Timestamp(months[cut]), "unemployment_rate"] *= 3
    after, _ = load_features(changed, config, (MARKET, ECONOMY))
    np.testing.assert_allclose(after[: cut + 1], before[: cut + 1])
    for name in ("active_listing_count_growth12", "hotness_score_level", "unemployment_rate_level", "U_S_30_year_FRM_level"):
        assert not np.allclose(after[cut + 1 :, :, names.index(name)], before[cut + 1 :, :, names.index(name)]), name
