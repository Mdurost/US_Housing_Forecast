"""Champion/challenger gate: promote the candidate only if it beats the baseline and champion."""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from housing_forecast.artifacts import load_calibration, load_eval_model_and_frame
from housing_forecast.config import Config
from housing_forecast.evaluate import (
    MODEL_ROW,
    add_baselines,
    predict_windows,
    seasonal_scales,
    window_metrics,
)
from housing_forecast.provenance import ModelArtifacts, load_card, save_card, utc_now
from housing_forecast.tracking import MODEL_ARTIFACT_PATH, Tracker, metric_key

logger = logging.getLogger(__name__)


@dataclass
class PromotionDecision:
    promote: bool
    reason: str


@dataclass
class PromotionResult:
    decision: PromotionDecision
    candidate_metrics: pd.DataFrame
    champion_metrics: pd.DataFrame | None
    report_path: Path
    registered_version: str | None


def decide(
    candidate: float,
    baseline: float | None,
    champion: float | None,
    min_improvement: float = 0.0,
    metric: str = "MASE",
    min_improvement_vs_baseline: float = 0.0,
) -> PromotionDecision:
    """Lower is better. Candidate must beat the baseline (if given) and improve on the champion."""
    if baseline is not None and not candidate < baseline * (1 - min_improvement_vs_baseline):
        return PromotionDecision(
            False,
            f"candidate {metric} {candidate:.4f} does not beat baseline {baseline:.4f}"
            + (f" by {min_improvement_vs_baseline:.1%}" if min_improvement_vs_baseline else ""),
        )
    if champion is None:
        return PromotionDecision(True, f"no current champion; candidate {metric} {candidate:.4f}")
    threshold = champion * (1 - min_improvement)
    if not candidate < threshold:
        return PromotionDecision(
            False,
            f"candidate {metric} {candidate:.4f} does not improve on champion {champion:.4f}"
            + (f" by {min_improvement:.1%}" if min_improvement else ""),
        )
    return PromotionDecision(True, f"candidate {metric} {candidate:.4f} beats champion {champion:.4f}")


def check_backtest(config: Config, data_end: pd.Timestamp) -> tuple[bool, str]:
    """Whether a recent rolling backtest shows the model beating the baseline at enough forecast dates."""
    p = config.promotion
    if p.min_backtest_win_rate is None or not p.baseline_model:
        return True, "backtest check disabled"
    paths = sorted((config.resolve(config.paths.output_dir) / "backtest").glob("backtest_*_summary.json"))
    summary = json.loads(paths[-1].read_text(encoding="utf-8")) if paths else {}
    wins = (summary.get("tft_beats") or {}).get(p.baseline_model)
    if wins is None or not summary.get("data_end_date"):
        return False, f"no backtest against {p.baseline_model!r}; run `housing-forecast backtest`"
    end = pd.Timestamp(summary["data_end_date"])
    age = (data_end.year - end.year) * 12 + data_end.month - end.month
    if age > p.max_backtest_age_months:
        return False, f"backtest is {age} months old (max {p.max_backtest_age_months}); run `housing-forecast backtest`"
    n = summary["n_origins"]
    detail = f"beat {p.baseline_model!r} at {wins} of {n} backtest dates (needs {p.min_backtest_win_rate:.0%})"
    return wins / n >= p.min_backtest_win_rate, detail


def model_metric(metrics: pd.DataFrame, model: str, metric: str) -> float:
    row = metrics.loc[metrics["model"] == model, metric]
    if row.empty:
        raise KeyError(f"No {metric!r} for model {model!r} in evaluation results")
    return float(row.iloc[0])


def evaluate_bundle(
    raw: pd.DataFrame, config: Config, artifacts: ModelArtifacts
) -> tuple[pd.DataFrame, dict[str, str | int]]:
    """Score a bundle's evaluation model on the newest year, which it never saw in any form."""
    model, spec, frame = load_eval_model_and_frame(raw, config, artifacts)
    horizon = config.dataset.max_prediction_length
    last = int(frame["time_idx"].max())
    first = last - horizon + 1
    if first <= spec.training_cutoff + horizon:
        raise ValueError(
            f"The newest {horizon} months overlap this model's training or validation data; "
            "it was evaluated on newer data than is available now."
        )
    windows = add_baselines(predict_windows(model, frame, first, last, config), frame, spec.target, config)
    metrics = window_metrics(windows, seasonal_scales(frame, spec.target, first), load_calibration(artifacts))
    dates = frame.drop_duplicates("time_idx").set_index("time_idx")["date"]
    window = {"first": f"{dates[first]:%Y-%m-%d}", "last": f"{dates[last]:%Y-%m-%d}", "n_forecasts": len(windows)}
    return metrics, window


def _records(metrics: pd.DataFrame | None) -> list[dict] | None:
    """Metric rows with NaN as null, so the report is valid JSON."""
    if metrics is None:
        return None
    return [{k: (None if pd.isna(v) else v) for k, v in row.items()} for row in metrics.to_dict("records")]


def _archive_champion(champion: ModelArtifacts, config: Config) -> Path | None:
    if not champion.exists():
        return None
    destination = config.resolve(config.paths.archive_dir) / utc_now().replace(":", "")
    destination.mkdir(parents=True, exist_ok=True)
    for path in champion.files():
        if path.is_file():
            shutil.copy2(path, destination / path.name)
    logger.info("Previous champion archived to %s", destination)
    return destination


def promote(raw: pd.DataFrame, config: Config, force: bool = False) -> PromotionResult:
    p = config.promotion
    candidate, champion = ModelArtifacts.candidate(config), ModelArtifacts.champion(config)
    if not candidate.exists():
        raise FileNotFoundError(f"No candidate model at {candidate.checkpoint}. Run `housing-forecast train` first.")

    candidate_metrics, window = evaluate_bundle(raw, config, candidate)
    champion_metrics, champion_note = None, None
    if champion.has_eval_model():
        champion_metrics, _ = evaluate_bundle(raw, config, champion)
    elif champion.exists():
        champion_note = ("champion predates evaluation models, so it can't be scored on data it never saw; "
                         "the candidate only had to beat the baseline")
        logger.warning("%s", champion_note)

    candidate_score = model_metric(candidate_metrics, MODEL_ROW, p.metric)
    baseline_score = model_metric(candidate_metrics, p.baseline_model, p.metric) if p.baseline_model else None
    champion_score = model_metric(champion_metrics, MODEL_ROW, p.metric) if champion_metrics is not None else None
    decision = decide(
        candidate_score, baseline_score, champion_score, p.min_improvement, p.metric, p.min_improvement_vs_baseline
    )
    backtest_ok, backtest_detail = check_backtest(config, pd.Timestamp(window["last"]))
    if decision.promote and not backtest_ok:
        decision = PromotionDecision(False, f"{decision.reason}, but {backtest_detail}")
    if force and not decision.promote:
        decision = PromotionDecision(True, f"forced: {decision.reason}")
    logger.info("Promotion %s: %s", "APPROVED" if decision.promote else "REJECTED", decision.reason)

    card = load_card(candidate.model_card)
    run_id = card.get("mlflow_run_id")
    holdout = {
        "data_end_date": window["last"],
        "window": window,
        "metric": p.metric,
        "margins": {"vs_baseline": p.min_improvement_vs_baseline, "vs_champion": p.min_improvement},
        "champion_note": champion_note,
        "candidate": _records(candidate_metrics),
        "champion": _records(champion_metrics),
        "backtest": {"passed": backtest_ok, "detail": backtest_detail},
        "decision": {"promote": decision.promote, "reason": decision.reason, "forced": force},
        "candidate_run_id": run_id,
        "champion_run_id": load_card(champion.model_card).get("mlflow_run_id"),
        "evaluated_at": utc_now(),
    }
    report_path = (
        config.resolve(config.paths.output_dir) / "evaluation" / f"promotion_{window['last'][:7]}.json"
    )
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(holdout, indent=2), encoding="utf-8")

    tracker = Tracker(config)
    if run_id and not tracker.run_exists(run_id):
        logger.warning("Candidate MLflow run %s not found in the current tracking store; not logging.", run_id)
        run_id = None
    metrics = {
        f"holdout_{metric_key(row['model'])}_{name}": row[name]
        for row in candidate_metrics.to_dict("records")
        for name in ("MASE", "MAE", "RMSE", "MAPE")
    }
    metrics["holdout_champion_" + p.metric] = champion_score
    tracker.log_metrics(run_id, metrics)
    tracker.set_tags(run_id, {"promoted": decision.promote, "promotion_reason": decision.reason})
    tracker.log_artifact(run_id, report_path, "evaluation")

    registered_version = None
    if decision.promote:
        card.update({"holdout": holdout, "promoted_at": utc_now()})
        registered_version = tracker.register_champion(run_id, description=decision.reason)
        card["registered_version"] = registered_version
        save_card(card, candidate.model_card)
        tracker.log_artifact(run_id, candidate.model_card, MODEL_ARTIFACT_PATH)

        _archive_champion(champion, config)
        for source, target in zip(candidate.files(), champion.files()):
            target.parent.mkdir(parents=True, exist_ok=True)
            if source.is_file():
                shutil.copy2(source, target)
            else:
                target.unlink(missing_ok=True)  # never pair a new model with the old one's calibration
        logger.info("Candidate promoted to %s", champion.checkpoint)

    return PromotionResult(decision, candidate_metrics, champion_metrics, report_path, registered_version)
