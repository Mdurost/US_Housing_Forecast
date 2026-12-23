import json

import pandas as pd
import pytest

from housing_forecast.accuracy import ForecastQualityError, state_actuals, track_accuracy
from housing_forecast.cli import main


def _write_forecast(config, raw_panel, origin: str, scale: float, width: float, model_version="7"):
    """Forecast for 12 months after ``origin`` = actual * scale, interval actual*(1 +/- width)."""
    actuals = state_actuals(raw_panel, config).rename("actual").reset_index()
    dates = pd.date_range(pd.Timestamp(origin + "-01") + pd.DateOffset(months=1), periods=12, freq="MS")
    rows = []
    for state in actuals["state"].unique():
        for date in dates:
            match = actuals[(actuals["state"] == state) & (actuals["date"] == date)]
            base = float(match["actual"].iloc[0]) if len(match) else 300_000.0
            rows.append({"state": state, "date": date, "q10": base * (scale - width),
                         "median_forecast": base * scale, "q90": base * (scale + width)})
    directory = config.resolve(config.paths.output_dir) / "forecasts"
    directory.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(directory / f"state_forecast_{origin}.csv", index=False)
    (directory / f"forecast_metadata_{origin}.json").write_text(
        json.dumps({"model": {"registered_version": model_version, "mlflow_run_id": "run-x"}})
    )


def test_no_forecasts_yet(raw_panel, config):
    result = track_accuracy(raw_panel, config)
    assert result.summary["status"] == "no_data"
    assert result.details.empty


def test_realized_accuracy_metrics(raw_panel, config):
    # Origin 2021-12: 6 of the 12 forecast months (2022-01..06) have actuals in the panel.
    _write_forecast(config, raw_panel, "2021-12", scale=1.02, width=0.05)
    result = track_accuracy(raw_panel, config)
    details, summary = result.details, result.summary

    assert sorted(details["horizon"].unique()) == [1, 2, 3, 4, 5, 6]
    assert len(details) == 4 * 6
    assert details["model_version"].astype(str).eq("7").all()
    assert summary["overall"]["mape"] == pytest.approx(2.0, abs=1e-6)
    assert summary["overall"]["bias_pct"] == pytest.approx(2.0, abs=1e-6)
    assert summary["overall"]["interval_coverage"] == 1.0
    assert set(summary["by_horizon"]) == {1, 2, 3, 4, 5, 6}
    assert summary["by_forecast_month"]["2021-12"]["n"] == 24
    assert summary["status"] == "ok"  # below min_observations, so thresholds are not enforced
    assert result.details_path.is_file() and result.summary_path.is_file()


def test_degraded_accuracy_raises(raw_panel, config):
    import dataclasses

    strict = dataclasses.replace(
        config, accuracy=dataclasses.replace(config.accuracy, min_observations=10, max_mape=5.0)
    )
    _write_forecast(strict, raw_panel, "2021-12", scale=1.10, width=0.02)
    with pytest.raises(ForecastQualityError) as excinfo:
        track_accuracy(raw_panel, strict)
    message = str(excinfo.value)
    assert "worse than seasonal-naive" in message
    assert "MAPE 10.00% exceeds 5.00%" in message
    assert "inside the 10-90% interval" in message

    result = track_accuracy(raw_panel, strict, fail_on_alert=False)
    assert result.summary["status"] == "degraded" and len(result.alerts) == 3


def test_alerts_only_judge_the_current_champion(raw_panel, config):
    import dataclasses

    strict = dataclasses.replace(config, accuracy=dataclasses.replace(config.accuracy, min_observations=10))
    _write_forecast(strict, raw_panel, "2021-12", scale=1.10, width=0.02)  # bad forecast by "run-x"
    card = strict.resolve(strict.paths.model_card)
    card.parent.mkdir(parents=True, exist_ok=True)

    card.write_text(json.dumps({"mlflow_run_id": "run-x"}))
    assert track_accuracy(raw_panel, strict, fail_on_alert=False).summary["recent"]["scope"] == "current champion"
    with pytest.raises(ForecastQualityError):
        track_accuracy(raw_panel, strict)

    # A newer champion has no matured forecasts yet: the old model's misses are reported, not alerted.
    card.write_text(json.dumps({"mlflow_run_id": "run-new"}))
    result = track_accuracy(raw_panel, strict)
    assert result.summary["status"] == "ok" and result.alerts == []
    assert result.summary["recent"]["scope"].startswith("previous models")
    assert result.summary["recent"]["skill_vs_seasonal_naive"] < 0


def test_lookback_excludes_old_forecasts(raw_panel, config):
    import dataclasses

    strict = dataclasses.replace(
        config, accuracy=dataclasses.replace(config.accuracy, min_observations=10, max_mape=5.0, lookback_months=6)
    )
    _write_forecast(strict, raw_panel, "2020-06", scale=1.20, width=0.01)  # bad but old
    _write_forecast(strict, raw_panel, "2021-12", scale=1.01, width=0.05)  # good and recent
    result = track_accuracy(raw_panel, strict)
    assert result.summary["recent"]["since_forecast_month"] == "2021-12"
    assert result.summary["recent"]["mape"] == pytest.approx(1.0, abs=1e-6)
    assert result.summary["overall"]["mape"] > 5.0
    assert result.summary["status"] == "ok"


def test_cli_accuracy_exit_codes(raw_panel, config, tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    _write_forecast(config, raw_panel, "2021-12", scale=1.10, width=0.02)
    path = tmp_path / "processed.csv"
    raw_panel.to_csv(path, index=False)
    base = ["--set", f"project_root={tmp_path.as_posix()}", "--set", f"paths.processed_data={path.as_posix()}",
            "--set", "tracking.enabled=false", "--set", "accuracy.min_observations=10"]
    assert main([*base, "accuracy"]) == 2
    assert main([*base, "accuracy", "--no-fail"]) == 0
