"""Command-line entry point: ``housing-forecast <command>`` or ``python -m housing_forecast``."""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from housing_forecast.config import OFFICIAL, Config, load_config

logger = logging.getLogger("housing_forecast")


def _data_tag(date: pd.Timestamp) -> str:
    return pd.Timestamp(date).strftime("%Y-%m")


def cmd_ingest(config: Config, args: argparse.Namespace) -> Path:
    from housing_forecast.clean import build_panel
    from housing_forecast.ingest import download_sources, load_snapshot

    if args.from_snapshot:
        sources = load_snapshot(args.from_snapshot)
    else:
        sources, _ = download_sources(config, snapshot=not args.no_snapshot)
    panel = build_panel(sources, config)

    if getattr(args, "no_validate", False):
        logger.warning("Skipping data validation (--no-validate).")
    else:
        from housing_forecast.validation import validate_or_raise

        # Raises before writing, so a bad download never replaces the last good dataset.
        validate_or_raise(panel, config)

    output = config.resolve(config.paths.processed_data)
    output.parent.mkdir(parents=True, exist_ok=True)
    panel.to_csv(output, index=False)
    logger.info("Processed data written to %s", output)
    return output


def _load_raw(config: Config) -> pd.DataFrame:
    from housing_forecast.features import load_processed_data

    return load_processed_data(config)


def cmd_validate(config: Config, args: argparse.Namespace) -> None:
    from housing_forecast.validation import validate_or_raise

    validate_or_raise(_load_raw(config), config)


def cmd_accuracy(config: Config, args: argparse.Namespace) -> None:
    from housing_forecast.accuracy import track_accuracy

    track_accuracy(_load_raw(config), config, fail_on_alert=not getattr(args, "no_fail", False))


def cmd_train(config: Config, args: argparse.Namespace) -> None:
    from housing_forecast.train import train

    train(_load_raw(config), config, data_path=config.resolve(config.paths.processed_data))


def _artifacts(config: Config, candidate: bool):
    from housing_forecast.provenance import ModelArtifacts

    return ModelArtifacts.candidate(config) if candidate else ModelArtifacts.champion(config)


def cmd_evaluate(config: Config, args: argparse.Namespace) -> Path:
    from housing_forecast.artifacts import load_calibration, load_model_and_frame
    from housing_forecast.evaluate import evaluate
    from housing_forecast.promote import evaluate_bundle

    candidate = getattr(args, "candidate", False)
    artifacts = _artifacts(config, candidate)
    raw = _load_raw(config)
    if artifacts.has_eval_model():
        metrics, window = evaluate_bundle(raw, config, artifacts)
        tag = window["last"][:7]
        logger.info("Scored the evaluation model on %s..%s (never used in training).", window["first"][:7], tag)
    else:
        logger.warning(
            "Legacy bundle without an evaluation model: scoring the deployed model on the newest months, "
            "which it was early-stopped on. These numbers are optimistic."
        )
        model, spec, frame = load_model_and_frame(raw, config, artifacts)
        metrics = evaluate(model, frame, spec.target, config, calibration=load_calibration(artifacts))
        tag = _data_tag(frame["date"].max())
    suffix = "_candidate" if candidate else ""
    output = config.resolve(config.paths.output_dir) / "evaluation" / f"metrics_{tag}{suffix}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output, index=False)
    logger.info("Evaluation metrics written to %s\n%s", output, metrics.to_string(index=False))
    return output


def cmd_backtest(config: Config, args: argparse.Namespace) -> Path:
    from housing_forecast.backtest import backtest

    return backtest(_load_raw(config), config, origins=args.origins, spacing_months=args.spacing).summary_path


def cmd_promote(config: Config, args: argparse.Namespace) -> bool:
    from housing_forecast.promote import promote

    result = promote(_load_raw(config), config, force=getattr(args, "force", False))
    logger.info("Promotion report written to %s", result.report_path)
    return result.decision.promote


def cmd_predict(config: Config, args: argparse.Namespace) -> Path:
    """Publish the champion model's forecast if it earned that, otherwise the statistical forecast."""
    from housing_forecast.provenance import ModelArtifacts, is_publishable, load_card, save_card, utc_now
    from housing_forecast.tracking import Tracker

    raw = _load_raw(config)
    card = load_card(ModelArtifacts.champion(config).model_card)
    use_model = is_publishable(card)
    result, history, national_history, metadata = (_model_forecast if use_model else _statistical_forecast)(raw, config)

    tag = _data_tag(result.last_observed_date)
    output_dir = config.resolve(config.paths.output_dir) / "forecasts"
    output_dir.mkdir(parents=True, exist_ok=True)
    state_path = output_dir / f"state_forecast_{tag}.csv"
    national_path = output_dir / f"national_forecast_{tag}.csv"
    history_path = output_dir / f"state_history_{tag}.csv"
    metadata_path = output_dir / f"forecast_metadata_{tag}.json"
    paths = [state_path, national_path, history_path, metadata_path]
    result.national.to_csv(national_path, index=False)
    # State-level actuals the forecast was built from (plus listing weights for the national view).
    history.rename(columns={config.features.target: "median_listing_price"}).sort_values(["state", "date"]).to_csv(
        history_path, index=False
    )
    if national_history is not None:
        national_history_path = output_dir / f"national_history_{tag}.csv"
        national_history.rename(columns={config.features.target: "median_listing_price"}).to_csv(
            national_history_path, index=False
        )
        paths.append(national_history_path)
    model_keys = ("mlflow_run_id", "registered_version", "created_at", "promoted_at")
    save_card(
        {
            "forecast_month": tag,
            "generated_at": utc_now(),
            "model": {k: card.get(k) for k in model_keys} if use_model else {},
            "national_weighting": config.forecast.national_weighting if national_history is None else OFFICIAL,
            **metadata,
        },
        metadata_path,
    )
    # Last: a forecast month becomes visible to the API when its state file exists.
    result.state.to_csv(state_path, index=False)

    if use_model:
        # Attach forecasts to the champion's MLflow run so each model's predictions are traceable.
        Tracker(config).attach_artifacts(
            card.get("mlflow_run_id"), paths, f"forecasts/{tag}"
        )
    national = result.national.set_index("date").round(0).reset_index()
    logger.info("Forecasts written to %s\n%s", output_dir, national.to_string(index=False))
    return output_dir


def _statistical_forecast(raw: pd.DataFrame, config: Config):
    from housing_forecast.features import target_rules
    from housing_forecast.statistical import statistical_forecast

    result = statistical_forecast(raw, config)
    metadata = {
        "forecaster": {"kind": "statistical", "id": result.method, "label": result.label, "backtest": result.backtest},
        "target": {"aggregation": config.features.aggregation, "cleaning": target_rules(config)},
        "interval": {
            "nominal_coverage": config.forecast.interval_coverage,
            "calibrated": True,
            "tested_coverage_state": result.backtest["state_coverage"],
            "tested_coverage_national": result.backtest["national_coverage"],
        },
    }
    return result.forecast, result.history, result.national_history, metadata


def _model_forecast(raw: pd.DataFrame, config: Config):
    from housing_forecast.artifacts import load_calibration, load_model_and_frame
    from housing_forecast.features import LISTING_WEIGHT, official_us_prices
    from housing_forecast.predict import anchor_national, forecast
    from housing_forecast.provenance import ModelArtifacts

    champion = ModelArtifacts.champion(config)
    model, spec, frame = load_model_and_frame(raw, config, champion)
    calibration = load_calibration(champion)
    if calibration is None:
        logger.warning("No interval calibration for this model: the 10-90%% range is the raw model output.")
    tested = (calibration.test or {}) if calibration else {}
    metadata = {
        "forecaster": {"kind": "model", "id": "tft", "label": "Temporal Fusion Transformer"},
        "target": {"aggregation": spec.aggregation, "cleaning": spec.target_cleaning},
        "interval": {
            "nominal_coverage": calibration.coverage if calibration else None,
            "calibrated": calibration is not None,
            "tested_coverage_state": tested.get("state_calibrated"),
            "tested_coverage_national": tested.get("national_calibrated"),
        },
    }
    history = frame[["state", "date", spec.target] + ([LISTING_WEIGHT] if LISTING_WEIGHT in frame else [])]
    result = forecast(model, frame, spec, config, calibration)
    us_prices = official_us_prices(raw, config)
    if us_prices is None:
        return result, history, None, metadata
    result = anchor_national(result, frame, spec.target, us_prices, config)
    return result, history, us_prices.rename_axis("date").reset_index(), metadata


def cmd_tune(config: Config, args: argparse.Namespace) -> None:
    from housing_forecast.tune import tune

    tune(_load_raw(config), config, learning_rate=args.learning_rate)


def cmd_serve(config: Config, args: argparse.Namespace) -> None:
    import uvicorn

    from housing_forecast.api import create_app
    from housing_forecast.api.observability import configure_logging

    configure_logging(args.log_level, args.log_format)
    uvicorn.run(
        create_app(config),
        host=args.host,
        port=args.port,
        log_config=None,
        # Trust X-Forwarded-For only from these proxies, so rate limits key on the real client IP.
        proxy_headers=True,
        forwarded_allow_ips=args.forwarded_allow_ips,
        timeout_keep_alive=5,
        server_header=False,
    )


def cmd_run(config: Config, args: argparse.Namespace) -> None:
    if args.skip_ingest:
        cmd_validate(config, args)
    else:
        cmd_ingest(config, args)
    if not args.skip_train:
        cmd_train(config, args)
        if not cmd_promote(config, args):
            logger.warning("Candidate was not promoted.")
    cmd_predict(config, args)
    cmd_accuracy(config, args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="housing-forecast", description=__doc__)
    parser.add_argument("--config", type=Path, default=None, help="YAML config (default: configs/default.yaml)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a config value, e.g. --set trainer.max_epochs=5 (repeatable)",
    )
    parser.add_argument("--log-level", default="INFO")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_ingest_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("--from-snapshot", type=Path, help="Rebuild from a saved data/raw/<date> snapshot")
        p.add_argument("--no-snapshot", action="store_true", help="Do not save raw downloads")
        p.add_argument("--no-validate", action="store_true", help="Save the dataset even if validation fails")

    ingest = sub.add_parser("ingest", help="Download sources, validate, and build the processed dataset")
    add_ingest_args(ingest)
    ingest.set_defaults(func=cmd_ingest)
    sub.add_parser("validate", help="Validate the processed dataset (exit code 2 on failure)").set_defaults(
        func=cmd_validate
    )

    sub.add_parser("train", help="Train a candidate model -> models/candidate/ (tracked in MLflow)").set_defaults(
        func=cmd_train
    )
    evaluate = sub.add_parser("evaluate", help="Score a model vs naive baselines on the hold-out window")
    evaluate.add_argument("--candidate", action="store_true", help="Evaluate the candidate instead of the champion")
    evaluate.set_defaults(func=cmd_evaluate)
    promote = sub.add_parser("promote", help="Promote the candidate if it beats the baseline and the champion")
    promote.add_argument("--force", action="store_true", help="Promote even if the gate rejects the candidate")
    promote.set_defaults(func=cmd_promote)
    sub.add_parser("predict", help="Write the published 12-month forecasts").set_defaults(func=cmd_predict)
    accuracy = sub.add_parser("accuracy", help="Score past forecasts against actuals (exit code 2 if degraded)")
    accuracy.add_argument("--no-fail", action="store_true", help="Report threshold breaches without failing")
    accuracy.set_defaults(func=cmd_accuracy)

    backtest = sub.add_parser("backtest", help="Train/evaluate at several past forecast dates (slow)")
    backtest.add_argument("--origins", type=int, default=None, help="Number of forecast dates (default: config)")
    backtest.add_argument("--spacing", type=int, default=None, help="Months between forecast dates")
    backtest.set_defaults(func=cmd_backtest)

    tune = sub.add_parser("tune", help="LR finder + Optuna hyperparameter search (slow)")
    tune.add_argument("--learning-rate", type=float, help="Skip the LR finder and center the search here")
    tune.set_defaults(func=cmd_tune)

    run = sub.add_parser("run", help="ingest/validate -> train -> promote -> predict -> accuracy")
    add_ingest_args(run)
    run.add_argument("--skip-ingest", action="store_true", help="Use the existing processed dataset")
    run.add_argument("--skip-train", action="store_true", help="Only update data, forecast and accuracy (minutes)")
    run.add_argument("--force", action="store_true", help="Promote the new model even if the gate rejects it")
    run.set_defaults(func=cmd_run)

    serve = sub.add_parser("serve", help="Start the FastAPI service (forecasts + Airflow pipeline control)")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--log-format", choices=["json", "text"], default=os.environ.get("LOG_FORMAT", "json"))
    serve.add_argument(
        "--forwarded-allow-ips",
        default=os.environ.get("FORWARDED_ALLOW_IPS", "127.0.0.1"),
        help="Comma-separated proxy IPs trusted for X-Forwarded-For ('*' only behind a trusted proxy)",
    )
    serve.set_defaults(func=cmd_serve)
    return parser


def main(argv: list[str] | None = None) -> int:
    # pytorch-forecasting renders validation plots; use a non-GUI backend for headless runs.
    os.environ.setdefault("MPLBACKEND", "Agg")
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config, args.overrides)
    from housing_forecast.accuracy import ForecastQualityError
    from housing_forecast.validation import DataValidationError

    try:
        args.func(config, args)
    except (DataValidationError, ForecastQualityError) as exc:
        logger.error("%s", exc)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
