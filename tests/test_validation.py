import dataclasses
import datetime as dt
import json

import numpy as np
import pandas as pd
import pytest

from housing_forecast.cli import main
from housing_forecast.features import FeatureSpec
from housing_forecast.validation import DataValidationError, validate_or_raise, validate_panel

TODAY = dt.date(2022, 7, 15)  # synthetic panel ends 2022-06


@pytest.fixture
def vconfig(config):
    validation = dataclasses.replace(config.validation, min_states_latest_month=4)
    return dataclasses.replace(config, validation=validation)


def _failed(report):
    return {c.name for c in report.checks if not c.passed}


def test_clean_panel_passes(raw_panel, vconfig):
    report = validate_panel(raw_panel, vconfig, today=TODAY)
    assert report.passed, report.summary()
    assert report.data_end_date == "2022-06-01"
    assert report.warnings == []


def test_missing_required_column_stops_early(raw_panel, vconfig):
    report = validate_panel(raw_panel.drop(columns=["state"]), vconfig, today=TODAY)
    assert not report.passed
    assert _failed(report) == {"required_columns"}


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda df: pd.concat([df, df.tail(1)]), "unique_county_month"),
        (lambda df: df[~((df["date"] == df["date"].max()) & (df["state"] == "ny"))], "states_in_latest_month"),
        (lambda df: df[~((df["date"] == df["date"].max()) & df["county_fips"].str.endswith(("1", "2")))],
         "latest_month_row_count"),
        (lambda df: df.assign(active_listing_count=np.where(df["date"] == df["date"].max(), np.nan,
                                                            df["active_listing_count"])),
         "critical_columns_populated"),
        (lambda df: df.assign(median_listing_price=np.where(df["date"] == df["date"].max(), 5.0,
                                                            df["median_listing_price"])),
         "target_in_range"),
        (lambda df: pd.concat([df, df.tail(1).assign(date=pd.Timestamp("2030-01-01"))]), "no_future_dates"),
        (lambda df: df.drop(columns=["official_us_price"]), "official_prices_present"),
        (lambda df: df.assign(official_state_price=df["official_state_price"].mask(
            (df["date"] == df["date"].max()) & (df["state"] == "ny"))), "official_prices_present"),
        (lambda df: df.assign(official_us_price=df["official_us_price"].mask(df["date"] == "2020-03-01")),
         "official_prices_present"),
    ],
    ids=["duplicates", "missing_state", "row_drop", "sparse_critical", "bad_prices", "future_dates",
         "no_official_column", "official_state_late", "official_us_gap"],
)
def test_errors_are_detected(raw_panel, vconfig, mutate, expected):
    report = validate_panel(mutate(raw_panel.copy()), vconfig, today=TODAY)
    assert not report.passed
    assert expected in {c.name for c in report.errors}


def test_staleness(raw_panel, vconfig):
    report = validate_panel(raw_panel, vconfig, today=dt.date(2022, 11, 1))
    assert report.passed and "data_freshness_warning" in {c.name for c in report.warnings}
    report = validate_panel(raw_panel, vconfig, today=dt.date(2023, 6, 1))
    assert "data_freshness" in {c.name for c in report.errors}


def test_warnings_do_not_block(raw_panel, vconfig):
    latest = raw_panel["date"] == raw_panel["date"].max()
    jumped = raw_panel.assign(
        official_state_price=np.where(latest & (raw_panel["state"] == "ca"), raw_panel["official_state_price"] * 1.5,
                                      raw_panel["official_state_price"]),
        unemployment_rate=np.where(latest, np.nan, raw_panel["unemployment_rate"]),
    )
    report = validate_panel(jumped, vconfig, today=TODAY)
    assert report.passed
    assert {c.name for c in report.warnings} == {"state_price_changes", "missingness_increase"}


def test_champion_schema_and_new_data_checks(raw_panel, vconfig):
    models = vconfig.resolve(vconfig.paths.model_card).parent
    models.mkdir(parents=True)
    FeatureSpec(
        target="median_listing_price", start_date="2018-01-01", training_cutoff=40,
        dropped_correlated_columns=[], impute_columns=["active_listing_count", "U_S_30_year_FRM", "gone_column"],
        impute_medians={}, missing_indicator_columns=[], time_varying_unknown_reals=[],
    ).save(vconfig.resolve(vconfig.paths.feature_spec))
    (models / "model_card.json").write_text(json.dumps({"data": {"end_date": "2022-06-01"}}))

    report = validate_panel(raw_panel, vconfig, today=TODAY)
    schema = next(c for c in report.checks if c.name == "champion_features_present")
    assert not schema.passed and schema.value == ["gone_column"]
    assert "new_data_since_champion" in {c.name for c in report.warnings}


def test_validate_or_raise_writes_report(raw_panel, vconfig):
    bad = raw_panel.drop(columns=["median_listing_price"])
    with pytest.raises(DataValidationError, match="required_columns"):
        validate_or_raise(bad, vconfig)
    report = json.loads(next(vconfig.resolve(vconfig.paths.output_dir).glob("validation/*.json")).read_text())
    assert report["status"] == "failed" and report["errors"] >= 1


def test_cli_validate_exit_codes(raw_panel, tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    path = tmp_path / "processed.csv"
    raw_panel.to_csv(path, index=False)
    base = ["--set", f"project_root={tmp_path.as_posix()}", "--set", f"paths.processed_data={path.as_posix()}",
            "--set", "tracking.enabled=false", "--set", "validation.max_staleness_months=1000"]
    assert main([*base, "--set", "validation.min_states_latest_month=4", "validate"]) == 0
    assert main([*base, "validate"]) == 2  # default requires 51 states
