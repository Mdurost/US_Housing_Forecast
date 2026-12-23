"""Realized accuracy of past forecasts: compare every saved forecast with actuals once they arrive."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from housing_forecast.config import Config
from housing_forecast.features import state_target_series
from housing_forecast.provenance import ModelArtifacts, load_card, utc_now

logger = logging.getLogger(__name__)

_STATE_FILE = re.compile(r"^state_forecast_(\d{4}-\d{2})\.csv$")


class ForecastQualityError(RuntimeError):
    """Raised when realized forecast accuracy breaches the configured thresholds."""


@dataclass
class AccuracyResult:
    details: pd.DataFrame
    summary: dict[str, Any]
    details_path: Path
    summary_path: Path

    @property
    def alerts(self) -> list[str]:
        return self.summary["alerts"]


LEGACY_TARGET = {"aggregation": "mean", "cleaning": None}


def state_actuals(
    raw: pd.DataFrame, config: Config, aggregation: str = "mean", cleaning: dict | None = None
) -> pd.Series:
    """State x month actuals built exactly like the forecasting model's training target."""
    return state_target_series(raw, config, aggregation, cleaning)


def _statistical_id(metadata: dict[str, Any]) -> str | None:
    """Stable identity for forecasts that don't come from a trained model."""
    forecaster = metadata.get("forecaster") or {}
    return f"statistical:{forecaster['id']}" if forecaster.get("kind") == "statistical" else None


def current_forecaster_id(forecast_dir: Path, config: Config) -> str | None:
    """Who makes the published forecast now: the newest forecast's method, else the champion model."""
    paths = sorted(forecast_dir.glob("forecast_metadata_*.json")) if forecast_dir.is_dir() else []
    newest = json.loads(paths[-1].read_text(encoding="utf-8")) if paths else {}
    return _statistical_id(newest) or load_card(ModelArtifacts.champion(config).model_card).get("mlflow_run_id")


def load_forecasts(forecast_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(forecast_dir.glob("state_forecast_*.csv")) if forecast_dir.is_dir() else []:
        match = _STATE_FILE.match(path.name)
        if not match:
            continue
        frame = pd.read_csv(path, parse_dates=["date"])
        frame["forecast_month"] = match.group(1)
        metadata = forecast_dir / f"forecast_metadata_{match.group(1)}.json"
        model = json.loads(metadata.read_text(encoding="utf-8")).get("model", {}) if metadata.is_file() else {}
        metadata_json = json.loads(metadata.read_text(encoding="utf-8")) if metadata.is_file() else {}
        frame["model_run_id"] = model.get("mlflow_run_id") or _statistical_id(metadata_json)
        frame["model_version"] = model.get("registered_version")
        # Forecasts must be scored against the target definition the model was trained on.
        frame["target_key"] = json.dumps(metadata_json.get("target") or LEGACY_TARGET, sort_keys=True)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def score_forecasts(forecasts: pd.DataFrame, actuals: pd.Series) -> pd.DataFrame:
    """One row per forecast state-month that now has an actual value."""
    if forecasts.empty:
        return pd.DataFrame()
    df = forecasts.copy()
    df["state"] = df["state"].astype(str)
    df["origin"] = pd.to_datetime(df["forecast_month"] + "-01")
    df["horizon"] = (df["date"].dt.year - df["origin"].dt.year) * 12 + df["date"].dt.month - df["origin"].dt.month
    df["seasonal_date"] = df["date"] - pd.DateOffset(months=12)

    look = actuals.rename("value").reset_index()
    df = df.merge(look.rename(columns={"value": "actual"}), on=["state", "date"], how="left")
    df = df.merge(
        look.rename(columns={"date": "origin", "value": "persistence"}), on=["state", "origin"], how="left"
    )
    df = df.merge(
        look.rename(columns={"date": "seasonal_date", "value": "seasonal_naive"}),
        on=["state", "seasonal_date"],
        how="left",
    ).drop(columns=["origin", "seasonal_date"])

    df = df.dropna(subset=["actual"]).copy()
    df["error"] = df["median_forecast"] - df["actual"]
    df["abs_error"] = df["error"].abs()
    df["pct_error"] = df["error"] / df["actual"] * 100
    df["abs_pct_error"] = df["pct_error"].abs()
    if {"q10", "q90"} <= set(df.columns):
        df["in_interval"] = (df["actual"] >= df["q10"]) & (df["actual"] <= df["q90"])
    df["persistence_abs_error"] = (df["persistence"] - df["actual"]).abs()
    df["seasonal_abs_error"] = (df["seasonal_naive"] - df["actual"]).abs()
    return df.sort_values(["forecast_month", "state", "date"]).reset_index(drop=True)


def _metrics(group: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {
        "n": len(group),
        "mae": float(group["abs_error"].mean()),
        "mape": float(group["abs_pct_error"].mean()),
        "bias_pct": float(group["pct_error"].mean()),
    }
    if "in_interval" in group:
        out["interval_coverage"] = float(group["in_interval"].mean())
    for name, column in (("persistence", "persistence_abs_error"), ("seasonal_naive", "seasonal_abs_error")):
        baseline = group[column].mean()
        out[f"skill_vs_{name}"] = float(1 - out["mae"] / baseline) if baseline and not np.isnan(baseline) else None
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


def summarize(
    details: pd.DataFrame, config: Config, data_end: pd.Timestamp, champion_run_id: str | None = None
) -> dict[str, Any]:
    """Accuracy overall, by forecast month and horizon; alert thresholds use recent champion forecasts.

    Alerts fire when the current production model, over forecasts made in the lookback window,
    is worse than seasonal-naive or its 10-90% interval misses too often. Forecasts by replaced
    models are still reported but don't trigger alerts: nothing can be done about them.
    """
    a = config.accuracy
    summary: dict[str, Any] = {
        "evaluated_at": utc_now(),
        "actuals_through": data_end.strftime("%Y-%m-%d"),
        "thresholds": {
            "lookback_months": a.lookback_months,
            "min_observations": a.min_observations,
            "min_skill_vs_seasonal_naive": a.min_skill_vs_seasonal_naive,
            "min_interval_coverage": a.min_interval_coverage,
            "max_mape": a.max_mape,
        },
        "champion_run_id": champion_run_id,
        "overall": None,
        "recent": None,
        "by_forecast_month": {},
        "by_horizon": {},
        "alerts": [],
    }
    if details.empty:
        summary["status"] = "no_data"
        return summary

    summary["overall"] = _metrics(details)
    summary["by_forecast_month"] = {m: _metrics(g) for m, g in details.groupby("forecast_month")}
    summary["by_horizon"] = {int(h): _metrics(g) for h, g in details.groupby("horizon")}

    cutoff = (data_end - pd.DateOffset(months=a.lookback_months)).strftime("%Y-%m")
    recent = details[details["forecast_month"] >= cutoff]
    enforce = True
    if champion_run_id and "model_run_id" in recent and (recent["model_run_id"] == champion_run_id).any():
        recent = recent[recent["model_run_id"] == champion_run_id]
        scope = "current champion"
    elif champion_run_id:
        scope = "previous models (current champion has no matured forecasts yet)"
        enforce = False
    else:
        scope = "all models"
    if not recent.empty:
        summary["recent"] = {"since_forecast_month": cutoff, "scope": scope, **_metrics(recent)}
        if enforce and len(recent) >= a.min_observations:
            r = summary["recent"]
            where = f"forecasts since {cutoff} by {scope}, n={len(recent)}"
            skill = r.get("skill_vs_seasonal_naive")
            if a.min_skill_vs_seasonal_naive is not None and skill is not None and skill < a.min_skill_vs_seasonal_naive:
                summary["alerts"].append(
                    f"Model error is {-skill:.0%} worse than seasonal-naive (same month last year) ({where})"
                    if skill < 0 else f"Skill vs seasonal-naive {skill:.2f} below {a.min_skill_vs_seasonal_naive:.2f} "
                    f"({where})"
                )
            coverage = r.get("interval_coverage")
            if a.min_interval_coverage is not None and coverage is not None and coverage < a.min_interval_coverage:
                summary["alerts"].append(
                    f"Only {coverage:.0%} of actuals fell inside the 10-90% interval "
                    f"(min {a.min_interval_coverage:.0%}; {where})"
                )
            if a.max_mape is not None and r["mape"] > a.max_mape:
                summary["alerts"].append(f"Realized MAPE {r['mape']:.2f}% exceeds {a.max_mape:.2f}% ({where})")
    summary["status"] = "degraded" if summary["alerts"] else "ok"
    return summary


def track_accuracy(raw: pd.DataFrame, config: Config, fail_on_alert: bool = True) -> AccuracyResult:
    from housing_forecast.tracking import Tracker

    output_dir = config.resolve(config.paths.output_dir)
    forecasts = load_forecasts(output_dir / "forecasts")
    parts, data_end = [], pd.to_datetime(raw["date"]).max().to_period("M").to_timestamp()
    for key, group in forecasts.groupby("target_key") if not forecasts.empty else []:
        target = json.loads(key)
        actuals = state_actuals(raw, config, target.get("aggregation", "mean"), target.get("cleaning"))
        parts.append(score_forecasts(group, actuals))
    details = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if not details.empty:
        details = details.sort_values(["forecast_month", "state", "date"]).reset_index(drop=True)
    champion_run_id = current_forecaster_id(output_dir / "forecasts", config)
    summary = summarize(details, config, data_end, champion_run_id)

    accuracy_dir = output_dir / "accuracy"
    accuracy_dir.mkdir(parents=True, exist_ok=True)
    details_path = accuracy_dir / "forecast_accuracy.csv"
    summary_path = accuracy_dir / "accuracy_summary.json"
    details.to_csv(details_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tracker = Tracker(config)
    if tracker.enabled and summary["overall"]:
        run_id = tracker.start_run(
            f"accuracy-{data_end:%Y-%m}",
            tags={"stage": "monitoring", "status": summary["status"]},
            experiment_name=f"{config.tracking.experiment_name}-monitoring",
        )
        metrics = {f"overall_{k}": v for k, v in summary["overall"].items() if isinstance(v, (int, float))}
        if summary["recent"]:
            metrics.update({f"recent_{k}": v for k, v in summary["recent"].items() if isinstance(v, (int, float))})
        for horizon, values in summary["by_horizon"].items():
            metrics[f"mape_h{horizon:02d}"] = values["mape"]
        tracker.log_metrics(run_id, metrics)
        for path in (details_path, summary_path):
            tracker.log_artifact(run_id, path)
        tracker.end_run(run_id)

    result = AccuracyResult(details, summary, details_path, summary_path)
    if summary["status"] == "no_data":
        logger.info("No forecasts with realized actuals yet (actuals through %s).", summary["actuals_through"])
    else:
        recent = summary["recent"] or summary["overall"]
        logger.info(
            "Forecast accuracy (%s): n=%d MAPE=%.2f%% coverage=%s bias=%+.2f%% | written to %s",
            summary["status"], recent["n"], recent["mape"], recent.get("interval_coverage"),
            recent["bias_pct"], accuracy_dir,
        )
    if result.alerts and fail_on_alert:
        raise ForecastQualityError("; ".join(result.alerts))
    return result
