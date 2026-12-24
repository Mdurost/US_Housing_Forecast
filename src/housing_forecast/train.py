"""Train a candidate TFT with an honest evaluation, calibrated intervals, and a full-data refit.

Timeline for the newest data month T and horizon H (12):

    ... training ... | validation (T-2H+1 .. T-H) | test (T-H+1 .. T)
    evaluation model: fit on training, early-stopped + interval-calibrated on validation,
                      scored once on test (never used for any decision during training)
    deployed model:   same method refit on all months through T for the epoch count chosen above
"""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from pytorch_forecasting import TemporalFusionTransformer

from housing_forecast.calibration import Calibration, apply_calibration, fit_calibration, interval_coverage
from housing_forecast.config import Config
from housing_forecast.dataset import (
    build_training_dataset,
    build_window_dataset,
    train_dataloader,
    val_dataloader,
)
from housing_forecast.evaluate import (
    add_baselines,
    interval_quantiles,
    national_windows,
    predict_windows,
    seasonal_scales,
    window_metrics,
)
from housing_forecast.features import FeatureSpec, fit_features
from housing_forecast.modeling import (
    build_model,
    build_refit_trainer,
    build_trainer,
    load_model,
    seed_everything,
)
from housing_forecast.provenance import ModelArtifacts, data_summary, git_info, save_card, utc_now
from housing_forecast.tracking import MODEL_ARTIFACT_PATH, Tracker, metric_key

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    checkpoint_path: Path
    model: TemporalFusionTransformer
    spec: FeatureSpec
    frame: pd.DataFrame
    best_epoch: int
    best_val_loss: float | None
    epochs_trained: int
    calibration: Calibration
    test_metrics: pd.DataFrame
    windows: dict[str, dict[str, str]]


@dataclass
class TrainResult:
    artifacts: ModelArtifacts
    best_val_loss: float | None
    run_id: str | None
    spec: FeatureSpec
    frame: pd.DataFrame
    evaluation: EvaluationResult


def _month(frame: pd.DataFrame, idx: int) -> str:
    return pd.Timestamp(frame.loc[frame["time_idx"] == idx, "date"].iloc[0]).strftime("%Y-%m")


def train_evaluation_model(
    raw: pd.DataFrame,
    config: Config,
    extra_loggers: list | None = None,
    checkpoint_dir: Path | None = None,
) -> EvaluationResult:
    """Fit on all but the newest 2 x horizon months, calibrate on validation, score on test."""
    horizon = config.dataset.max_prediction_length
    frame, spec = fit_features(raw, config, holdout_months=2 * horizon)
    cutoff = spec.training_cutoff
    val_first, val_last = cutoff + 1, cutoff + horizon
    test_first, test_last = cutoff + horizon + 1, int(frame["time_idx"].max())

    training = build_training_dataset(frame, spec, config)
    validation = build_window_dataset(training, frame, val_first, val_last)
    model = build_model(training, config)
    trainer, checkpoint = build_trainer(config, extra_loggers=extra_loggers, checkpoint_dir=checkpoint_dir)
    trainer.fit(model, train_dataloaders=train_dataloader(training, config),
                val_dataloaders=val_dataloader(validation, config))
    if not checkpoint.best_model_path:
        raise RuntimeError("Training finished without producing a checkpoint.")
    best_path = Path(checkpoint.best_model_path)
    best_epoch = int(torch.load(best_path, map_location="cpu", weights_only=False)["epoch"]) + 1
    best = load_model(best_path)
    best_score = checkpoint.best_model_score
    windows = {
        "training": {"last": _month(frame, cutoff)},
        "validation": {"first": _month(frame, val_first), "last": _month(frame, val_last)},
        "test": {"first": _month(frame, test_first), "last": _month(frame, test_last)},
    }

    # Interval calibration on the validation window (used only for early stopping, never for weights).
    lower_q, upper_q = interval_quantiles(config)
    weighting = config.forecast.national_weighting
    val_windows = predict_windows(best, frame, val_first, val_last, config)
    calibration = fit_calibration(
        val_windows, national_windows(val_windows, frame, weighting), upper_q - lower_q, horizon
    )
    calibration.window = windows["validation"]

    # One-shot score on the untouched test window.
    test_windows = predict_windows(best, frame, test_first, test_last, config)
    test_windows = add_baselines(test_windows, frame, spec.target, config)
    metrics = window_metrics(test_windows, seasonal_scales(frame, spec.target, test_first), calibration)
    national_test = national_windows(test_windows, frame, weighting)
    calibration.test = {
        "window": windows["test"],
        "n_state": len(test_windows),
        "state_raw": interval_coverage(test_windows),
        "state_calibrated": interval_coverage(apply_calibration(test_windows, calibration)),
        "national_raw": interval_coverage(national_test),
        "national_calibrated": interval_coverage(apply_calibration(national_test, calibration, national=True)),
    }
    logger.info(
        "Evaluation model | best epoch %d | test %s..%s | TFT MASE %.3f vs seasonal-naive %.3f | "
        "q10-q90 coverage raw %.0f%% -> calibrated %.0f%% (target %.0f%%)",
        best_epoch, windows["test"]["first"], windows["test"]["last"],
        metrics.loc[0, "MASE"], metrics.loc[2, "MASE"],
        100 * (calibration.test["state_raw"] or 0), 100 * (calibration.test["state_calibrated"] or 0),
        100 * calibration.coverage,
    )
    return EvaluationResult(
        checkpoint_path=best_path,
        model=best,
        spec=spec,
        frame=frame,
        best_epoch=best_epoch,
        best_val_loss=float(best_score) if best_score is not None else None,
        epochs_trained=int(trainer.current_epoch),
        calibration=calibration,
        test_metrics=metrics,
        windows=windows,
    )


def refit_full_data(
    raw: pd.DataFrame, config: Config, reuse: FeatureSpec, epochs: int, destination: Path,
    extra_loggers: list | None = None,
) -> tuple[FeatureSpec, int]:
    """Retrain the same features/hyperparameters on every month for a fixed epoch count."""
    seed_everything(config.seed)
    frame, spec = fit_features(raw, config, holdout_months=0, reuse=reuse)
    training = build_training_dataset(frame, spec, config)
    model = build_model(training, config)
    trainer = build_refit_trainer(config, epochs, extra_loggers)
    trainer.fit(model, train_dataloaders=train_dataloader(training, config))
    destination.parent.mkdir(parents=True, exist_ok=True)
    trainer.save_checkpoint(destination)
    return spec, int(model.size())


def _metric_rows(metrics: pd.DataFrame) -> list[dict[str, Any]]:
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in metrics.to_dict("records")]


def train(raw: pd.DataFrame, config: Config, data_path: Path | None = None) -> TrainResult:
    """Train on ``raw`` and write the candidate bundle to ``paths.candidate_dir``."""
    seed_everything(config.seed)
    artifacts = ModelArtifacts.candidate(config)
    tracker = Tracker(config)
    data = data_summary(data_path, raw)
    git = git_info(config.project_root)

    run_id = tracker.start_run(
        run_name=f"train-{data['end_date'][:7]}",
        tags={"stage": "train", "git_commit": git["commit"], "git_dirty": git["dirty"]},
    )
    try:
        tracker.log_params(run_id, {**config.to_dict(), "data": data})
        mlflow_logger = tracker.lightning_logger(run_id)
        evaluation = train_evaluation_model(raw, config, [mlflow_logger] if mlflow_logger else None)
        spec = evaluation.spec
        tracker.log_params(run_id, {
            "features.n_unknown_reals": len(spec.time_varying_unknown_reals),
            "features.dropped_correlated": ",".join(spec.dropped_correlated_columns),
            "features.training_cutoff": spec.training_cutoff,
            "features.aggregation": spec.aggregation,
        })

        for path in artifacts.files():
            path.unlink(missing_ok=True)
        artifacts.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(evaluation.checkpoint_path, artifacts.eval_checkpoint)
        spec.save(artifacts.eval_feature_spec)
        evaluation.calibration.save(artifacts.calibration)

        if config.trainer.refit_on_full_data:
            refit_logger = tracker.lightning_logger(run_id, prefix="refit")
            deploy_spec, n_parameters = refit_full_data(
                raw, config, spec, evaluation.best_epoch, artifacts.checkpoint,
                [refit_logger] if refit_logger else None,
            )
        else:
            shutil.copy(evaluation.checkpoint_path, artifacts.checkpoint)
            deploy_spec, n_parameters = spec, int(evaluation.model.size())
        deploy_spec.save(artifacts.feature_spec)

        metrics = evaluation.test_metrics
        card = {
            "created_at": utc_now(),
            "mlflow_run_id": run_id,
            "git": git,
            "data": data,
            "target": {"aggregation": spec.aggregation, "cleaning": spec.target_cleaning},
            "best_val_loss": evaluation.best_val_loss,
            "best_epoch": evaluation.best_epoch,
            "epochs_trained": evaluation.epochs_trained,
            "n_parameters": n_parameters,
            "evaluation": {
                "description": "Evaluation model trained through {training}, early-stopped and interval-"
                "calibrated on {vfirst}..{vlast}, scored once on {tfirst}..{tlast} (never seen).".format(
                    training=evaluation.windows["training"]["last"],
                    vfirst=evaluation.windows["validation"]["first"],
                    vlast=evaluation.windows["validation"]["last"],
                    tfirst=evaluation.windows["test"]["first"],
                    tlast=evaluation.windows["test"]["last"],
                ),
                "windows": evaluation.windows,
                "metrics": _metric_rows(metrics),
                "n_forecasts": int(metrics.attrs.get("n", 0)),
            },
            "calibration": {
                "coverage": evaluation.calibration.coverage,
                "validation": evaluation.calibration.validation,
                "test": evaluation.calibration.test,
            },
            "refit": {
                "enabled": config.trainer.refit_on_full_data,
                "epochs": evaluation.best_epoch,
                "trained_through": deploy_spec.last_observed_date,
            },
            "config": config.to_dict(),
        }
        save_card(card, artifacts.model_card)

        logged = {"best_val_loss": evaluation.best_val_loss, "best_epoch": evaluation.best_epoch}
        for row in metrics.to_dict("records"):
            for name in ("MASE", "MAE", "RMSE", "MAPE"):
                logged[f"test_{metric_key(row['model'])}_{name}"] = row[name]
        for key, value in evaluation.calibration.test.items():
            if isinstance(value, (int, float)):
                logged[f"test_coverage_{key}"] = value
        tracker.log_metrics(run_id, logged)
        for path in artifacts.files():
            tracker.log_artifact(run_id, path, MODEL_ARTIFACT_PATH)
    except BaseException:
        tracker.end_run(run_id, status="FAILED")
        raise
    tracker.end_run(run_id)

    logger.info("Candidate bundle saved to %s", artifacts.checkpoint.parent)
    return TrainResult(artifacts, evaluation.best_val_loss, run_id, deploy_spec, evaluation.frame, evaluation)
