import dataclasses
import json

import numpy as np
import pandas as pd
import pandas.testing as pdt
import pytest

from housing_forecast.features import (
    FeatureSpec,
    clean_target,
    fit_features,
    holiday_month_flags,
    prepare_county_frame,
    select_correlated_columns,
    state_panel,
    target_cleaning_mask,
    transform_features,
)


def test_holiday_flags_mark_months_with_federal_holidays():
    flags = holiday_month_flags(pd.Series(pd.to_datetime(["2024-01-01", "2024-03-01", "2024-08-01", "2024-12-01"])))
    assert flags.tolist() == ["1", "0", "0", "1"]


def test_prepare_county_frame_cleans_columns(raw_panel, config):
    out = prepare_county_frame(raw_panel, config)
    assert "median_listing_price_mm" not in out
    assert "U_S_30_year_FRM" in out
    assert not {"county_fips", "city", "cbsa_code", "cbsa_title"} & set(out.columns)
    assert out["date"].min() == pd.Timestamp(config.features.min_date)
    assert set(out["is_holiday"]) == {"0", "1"}


def test_select_correlated_columns_drops_one_of_each_pair(raw_panel, config):
    county = prepare_county_frame(raw_panel, config)
    dropped = select_correlated_columns(county, 0.9, config.features.target)
    assert len({"active_listing_count", "total_listing_count"} & set(dropped)) == 1
    assert config.features.target not in dropped


def test_official_prices_are_the_target_but_never_a_feature(raw_panel, config):
    frame, spec = fit_features(raw_panel, config)
    assert spec.aggregation == "official" and spec.target_cleaning is None
    assert not [c for c in [*spec.time_varying_unknown_reals, *spec.dropped_correlated_columns] if "official" in c]
    row = frame[(frame["state"] == "tx") & (frame["date"] == "2021-05-01")].iloc[0]
    source = raw_panel[(raw_panel["state"] == "tx") & (raw_panel["date"] == "2021-05-01")]
    assert row[config.features.target] == source["official_state_price"].iloc[0]

    with pytest.raises(ValueError, match="ingest"):
        state_panel(raw_panel.drop(columns=["official_state_price"]), config)


def test_fit_features_imputes_without_touching_target(raw_panel, weighted_config):
    config = weighted_config
    frame, spec = fit_features(raw_panel, config)
    assert not frame[spec.time_varying_unknown_reals].isna().any().any()
    assert spec.time_varying_unknown_reals[0] == config.features.target
    assert "hotness_score_was_missing" in spec.missing_indicator_columns
    assert "listing_weight" not in spec.time_varying_unknown_reals
    assert frame["time_idx"].min() == 0
    assert spec.training_cutoff == frame["time_idx"].max() - config.dataset.max_prediction_length
    assert spec.aggregation == "listing_weighted" and spec.target_cleaning == config.features.target_cleaning

    # Target = listing-weighted mean of county medians.
    county = prepare_county_frame(raw_panel, config)
    expected = county.groupby(["state", "date"]).apply(
        lambda g: np.average(g[config.features.target], weights=g["_listings"]), include_groups=False
    )
    actual = frame.set_index(["state", "date"])[config.features.target]
    pdt.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False)


def test_legacy_mean_aggregation(raw_panel, config):
    legacy = dataclasses.replace(
        config, features=dataclasses.replace(config.features, aggregation="mean", target_cleaning=None)
    )
    frame, spec = fit_features(raw_panel, legacy)
    county = prepare_county_frame(raw_panel, legacy)
    expected = county.groupby(["state", "date"])[config.features.target].mean()
    actual = frame.set_index(["state", "date"])[config.features.target]
    pdt.assert_series_equal(actual.sort_index(), expected.sort_index(), check_names=False)
    assert spec.aggregation == "mean" and spec.target_cleaning is None


def test_target_cleaning_rules(raw_panel, config):
    rules = config.features.target_cleaning
    county = prepare_county_frame(raw_panel, config)
    target = config.features.target
    spike = county.index[(county["_county"] == "01001") & (county["date"] == "2020-06-01")][0]
    thin = county.index[(county["_county"] == "02002") & (county["date"] == "2020-06-01")][0]
    absurd = county.index[(county["_county"] == "03003") & (county["date"] == "2020-06-01")][0]
    county.loc[spike, target] *= 5
    county.loc[thin, "_listings"] = 2
    county.loc[absurd, target] = 1.0
    mask = target_cleaning_mask(county, target, rules)
    assert mask[spike] and mask[thin] and mask[absurd]
    assert mask.sum() == 3

    # Older models recorded a quality-flag weight; their target must stay reproducible.
    flagged = county.assign(quality_flag=np.where(county.index == spike, 1, 0))
    cleaned = clean_target(flagged, target, {**rules, "quality_flag_weight": 0.25})
    assert np.isnan(cleaned.loc[spike, target])
    assert cleaned.loc[spike, "_target_weight"] == pytest.approx(county.loc[spike, "_listings"] * 0.25)


def test_quality_flags_do_not_move_state_price(raw_panel, weighted_config):
    config = weighted_config
    flagged = raw_panel.copy()
    flagged.loc[(flagged["county_fips"] == "01001") & (flagged["date"] >= "2021-01-01"), "quality_flag"] = 1
    pdt.assert_frame_equal(state_panel(flagged, config), state_panel(raw_panel, config))


def test_cleaned_counties_do_not_move_state_target(raw_panel, weighted_config):
    config = weighted_config
    frame, _ = fit_features(raw_panel, config)
    spiked = raw_panel.copy()
    row = (spiked["county_fips"] == "01001") & (spiked["date"] == "2020-06-01")
    spiked.loc[row, config.features.target] *= 10
    spiked_frame, _ = fit_features(spiked, config)
    key = ["state", "date"]
    original = frame.set_index(key).loc[("ca", pd.Timestamp("2020-06-01")), config.features.target]
    after = spiked_frame.set_index(key).loc[("ca", pd.Timestamp("2020-06-01")), config.features.target]
    assert after == pytest.approx(original, rel=0.25)  # cleaned out, not a 10x outlier in the mean


def test_holdout_and_reuse(raw_panel, config):
    horizon = config.dataset.max_prediction_length
    frame, spec = fit_features(raw_panel, config, holdout_months=2 * horizon)
    assert spec.training_cutoff == frame["time_idx"].max() - 2 * horizon
    assert spec.holdout_months == 2 * horizon
    # Medians only come from training months.
    late = raw_panel.assign(unemployment_rate=np.where(raw_panel["date"] > "2022-01-01", 1000.0,
                                                       raw_panel["unemployment_rate"]))
    _, late_spec = fit_features(late, config, holdout_months=2 * horizon)
    assert late_spec.impute_medians["unemployment_rate"] == pytest.approx(spec.impute_medians["unemployment_rate"])

    refit_frame, refit_spec = fit_features(raw_panel, config, holdout_months=0, reuse=spec)
    assert refit_spec.training_cutoff == refit_frame["time_idx"].max()
    assert refit_spec.time_varying_unknown_reals == spec.time_varying_unknown_reals
    assert refit_spec.dropped_correlated_columns == spec.dropped_correlated_columns


def test_spec_round_trip_and_transform_reproduces_fit(raw_panel, config, tmp_path):
    frame, spec = fit_features(raw_panel, config)
    spec.save(tmp_path / "spec.json")
    loaded = FeatureSpec.load(tmp_path / "spec.json")
    assert loaded == spec
    pdt.assert_frame_equal(transform_features(raw_panel, loaded, config), frame)


def test_legacy_spec_files_default_to_mean_target(raw_panel, config, tmp_path):
    _, spec = fit_features(raw_panel, config)
    data = dataclasses.asdict(spec)
    for key in ("aggregation", "target_cleaning", "holdout_months"):
        data.pop(key)
    (tmp_path / "old.json").write_text(json.dumps(data))
    old = FeatureSpec.load(tmp_path / "old.json")
    assert old.aggregation == "mean" and old.target_cleaning is None and old.holdout_months == 12


def test_transform_uses_training_state_on_new_data(raw_panel, config):
    _, spec = fit_features(raw_panel, config)
    newer = raw_panel.copy()
    newer.loc[newer["date"] >= "2021-01-01", "hotness_score"] = float("nan")
    frame = transform_features(newer, spec, config)
    assert frame["time_idx"].min() == 0
    assert not frame[spec.time_varying_unknown_reals].isna().any().any()
