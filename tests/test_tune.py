"""Tuning must not see any month the TFT is later scored on."""

import dataclasses

import pandas as pd
import pytest
import yaml

from housing_forecast.tune import tune

TUNER = "pytorch_forecasting.models.temporal_fusion_transformer.tuning.optimize_hyperparameters"


@pytest.fixture
def searches(monkeypatch):
    """Replace the slow search with one trial, recording the datasets it was given."""
    calls = []

    def search(train_loader, val_loader, study, **kwargs):
        calls.append((train_loader.dataset, val_loader.dataset))
        study.optimize(lambda trial: trial.suggest_float("dropout", 0.1, 0.4), n_trials=1)
        return study

    monkeypatch.setattr(TUNER, search)
    return calls


def test_tuning_never_sees_a_test_month(raw_panel, config, searches):
    best = tune(raw_panel, config, learning_rate=0.01)

    # The oldest of the 4 backtests ends 9 months before the newest data and is tested on its last 3 months.
    newest = raw_panel["date"].max()
    first_test_month = newest - pd.DateOffset(months=9 + 2)
    last = first_test_month - pd.DateOffset(months=1)
    first = last - pd.DateOffset(months=2)
    assert best["validation_window"] == f"{first:%Y-%m}..{last:%Y-%m}"

    training, validation = searches[0]
    start = pd.Timestamp(config.features.min_date)
    last_idx = (last.year - start.year) * 12 + last.month - start.month
    assert int(validation.data["time"].max()) == last_idx
    assert int(training.data["time"].max()) == last_idx - 3  # validation months aren't trained on either

    saved = config.resolve(config.paths.output_dir) / "tuning" / f"{config.tuning.study_name}_best_params.yaml"
    assert yaml.safe_load(saved.read_text(encoding="utf-8")) == best


def test_study_only_resumes_on_the_same_months(raw_panel, config, searches):
    tune(raw_panel, config, learning_rate=0.01)
    tune(raw_panel, config, learning_rate=0.01)
    assert len(searches) == 2

    older = raw_panel[raw_panel["date"] < raw_panel["date"].max()]
    with pytest.raises(ValueError, match="tuning.study_name"):
        tune(older, config, learning_rate=0.01)
    renamed = dataclasses.replace(config, tuning=dataclasses.replace(config.tuning, study_name="next"))
    tune(older, renamed, learning_rate=0.01)
    assert len(searches) == 3
