"""Rolling-origin backtest: is the method reliably better than naive baselines across dates?

For each of ``origins`` forecast dates spaced ``spacing_months`` apart, data after that date is
hidden and the full evaluation procedure is repeated: train on the older months, early-stop and
calibrate on the next 12, score on the final 12. A single test window can flatter or punish a
model by chance; several give a range.

Caveat: Realtor.com and FRED revise past months, and the processed dataset holds the latest
revision, so earlier origins see slightly cleaner data than was available at the time.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from housing_forecast.config import Config
from housing_forecast.evaluate import LEVEL_SEASON_ROW, PERSISTENCE_ROW, SEASONAL_ROW
from housing_forecast.modeling import seed_everything
from housing_forecast.provenance import utc_now
from housing_forecast.tracking import Tracker, metric_key
from housing_forecast.train import train_evaluation_model

logger = logging.getLogger(__name__)


@dataclass
class BacktestResult:
    results: pd.DataFrame
    summary: dict
    results_path: Path
    summary_path: Path


def summarize(results: pd.DataFrame) -> dict:
    by_model = results.groupby("model")[["MASE", "MAE", "MAPE"]].mean().round(4)
    tft = results[results["model"] == "TFT"].set_index("origin")
    seasonal = results[results["model"] == "Seasonal naive (12-month)"].set_index("origin")
    persistence = results[results["model"] == "Persistence"].set_index("origin")
    level_season = results[results["model"] == LEVEL_SEASON_ROW].set_index("origin")
    return {
        "origins": sorted(results["origin"].unique().tolist()),
        "mean_by_model": by_model.to_dict("index"),
        "tft_beats_seasonal_naive": int((tft["MASE"] < seasonal["MASE"]).sum()),
        "tft_beats_persistence": int((tft["MASE"] < persistence["MASE"]).sum()),
        "tft_beats": {
            name: int((tft["MASE"] < rows["MASE"]).sum())
            for name, rows in ((SEASONAL_ROW, seasonal), (PERSISTENCE_ROW, persistence), (LEVEL_SEASON_ROW, level_season))
        },
        "n_origins": len(tft),
        "coverage_raw_mean": float(tft["coverage_raw"].mean()),
        "coverage_calibrated_mean": float(tft["Coverage"].mean()),
        "coverage_calibrated_min": float(tft["Coverage"].min()),
    }


def backtest(
    raw: pd.DataFrame, config: Config, origins: int | None = None, spacing_months: int | None = None
) -> BacktestResult:
    origins = origins or config.backtest.origins
    spacing = spacing_months or config.backtest.spacing_months
    raw = raw.assign(date=pd.to_datetime(raw["date"]))
    latest = raw["date"].max()
    output_dir = config.resolve(config.paths.output_dir) / "backtest"
    tracker = Tracker(config)
    run_id = tracker.start_run(
        f"backtest-{latest:%Y-%m}", tags={"stage": "backtest", "origins": origins, "spacing_months": spacing},
        experiment_name=f"{config.tracking.experiment_name}-backtest",
    )
    rows = []
    try:
        tracker.log_params(run_id, config.to_dict())
        for k in range(origins):
            end = latest - pd.DateOffset(months=k * spacing)
            seed_everything(config.seed)
            logger.info("Backtest origin %d/%d: data through %s", k + 1, origins, end.strftime("%Y-%m"))
            result = train_evaluation_model(
                raw[raw["date"] <= end], config, checkpoint_dir=output_dir / "checkpoints" / f"{end:%Y-%m}"
            )
            for row in result.test_metrics.to_dict("records"):
                rows.append({
                    "origin": end.strftime("%Y-%m"),
                    "test_first": result.windows["test"]["first"],
                    "test_last": result.windows["test"]["last"],
                    "best_epoch": result.best_epoch,
                    "coverage_raw": result.calibration.test.get("state_raw") if row["model"] == "TFT" else None,
                    "coverage_national": result.calibration.test.get("national_calibrated")
                    if row["model"] == "TFT" else None,
                    **row,
                })
                tracker.log_metrics(run_id, {f"{metric_key(row['model'])}_MASE": row["MASE"]}, step=k)
        results = pd.DataFrame(rows)
        summary = {
            "generated_at": utc_now(), "data_end_date": f"{latest:%Y-%m-%d}", "spacing_months": spacing,
            **summarize(results),
        }
        output_dir.mkdir(parents=True, exist_ok=True)
        results_path = output_dir / f"backtest_{latest:%Y-%m}.csv"
        summary_path = output_dir / f"backtest_{latest:%Y-%m}_summary.json"
        results.to_csv(results_path, index=False)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        tracker.log_metrics(run_id, {
            "tft_beats_seasonal_naive": summary["tft_beats_seasonal_naive"],
            "coverage_calibrated_mean": summary["coverage_calibrated_mean"],
            **{f"mean_{metric_key(m)}_MASE": v["MASE"] for m, v in summary["mean_by_model"].items()},
        })
        for path in (results_path, summary_path):
            tracker.log_artifact(run_id, path)
    except BaseException:
        tracker.end_run(run_id, status="FAILED")
        raise
    tracker.end_run(run_id)
    logger.info(
        "Backtest over %d origins: TFT beat seasonal-naive at %d, persistence at %d | mean MASE %s | "
        "calibrated coverage mean %.0f%% (min %.0f%%) | written to %s",
        summary["n_origins"], summary["tft_beats_seasonal_naive"], summary["tft_beats_persistence"],
        {m: v["MASE"] for m, v in summary["mean_by_model"].items()},
        100 * summary["coverage_calibrated_mean"], 100 * summary["coverage_calibrated_min"], output_dir,
    )
    return BacktestResult(results, summary, results_path, summary_path)
