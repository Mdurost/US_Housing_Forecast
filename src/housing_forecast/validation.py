"""Data validation for the county x month panel, run before the data is saved or used for training."""

from __future__ import annotations

import datetime as dt
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from housing_forecast.clean import STATE_PRICE, US_PRICE, drop_lag_columns
from housing_forecast.config import OFFICIAL, Config
from housing_forecast.features import (
    FeatureSpec,
    prepare_county_frame,
    sanitize_column_names,
    target_cleaning_mask,
    target_rules,
)
from housing_forecast.provenance import ModelArtifacts, is_publishable, load_card, utc_now

logger = logging.getLogger(__name__)

ERROR = "error"
WARNING = "warning"


@dataclass
class Check:
    name: str
    severity: str
    passed: bool
    detail: str
    value: Any = None


@dataclass
class ValidationReport:
    data_end_date: str | None
    rows: int
    checks: list[Check] = field(default_factory=list)
    validated_at: str = field(default_factory=utc_now)

    @property
    def errors(self) -> list[Check]:
        return [c for c in self.checks if c.severity == ERROR and not c.passed]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if c.severity == WARNING and not c.passed]

    @property
    def passed(self) -> bool:
        return not self.errors

    def add(self, name: str, severity: str, passed: bool, detail: str, value: Any = None) -> None:
        self.checks.append(Check(name, severity, bool(passed), detail, value))

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "passed" if self.passed else "failed",
            "data_end_date": self.data_end_date,
            "rows": self.rows,
            "errors": len(self.errors),
            "warnings": len(self.warnings),
            "validated_at": self.validated_at,
            "checks": [asdict(c) for c in self.checks],
        }

    def summary(self) -> str:
        lines = [f"Validation {'PASSED' if self.passed else 'FAILED'} ({self.data_end_date}, {self.rows:,} rows)"]
        for check in self.checks:
            mark = "ok  " if check.passed else ("FAIL" if check.severity == ERROR else "warn")
            lines.append(f"  [{mark}] {check.name}: {check.detail}")
        return "\n".join(lines)


class DataValidationError(RuntimeError):
    def __init__(self, report: ValidationReport):
        failed = "; ".join(f"{c.name}: {c.detail}" for c in report.errors)
        super().__init__(f"Data validation failed: {failed}")
        self.report = report


def _months_between(earlier: pd.Timestamp, later: pd.Timestamp) -> int:
    return (later.year - earlier.year) * 12 + later.month - earlier.month


def validate_panel(df: pd.DataFrame, config: Config, today: dt.date | None = None) -> ValidationReport:
    """Run all checks on a county x month panel (the processed dataset)."""
    v = config.validation
    target = config.features.target
    today = today or dt.date.today()

    missing_required = [c for c in v.required_columns if c not in df.columns]
    dates = pd.to_datetime(df["date"], errors="coerce") if "date" in df.columns else pd.Series(dtype="datetime64[ns]")
    latest = dates.max() if not dates.empty else pd.NaT
    report = ValidationReport(
        data_end_date=None if pd.isna(latest) else latest.strftime("%Y-%m-%d"), rows=len(df)
    )

    report.add(
        "required_columns", ERROR, not missing_required,
        "all present" if not missing_required else f"missing {missing_required}", missing_required,
    )
    if missing_required or pd.isna(latest):
        report.add("dates_parseable", ERROR, not pd.isna(latest), "no valid dates" if pd.isna(latest) else "ok")
        return report

    _check_model_schema(df, config, report)

    unparseable = int(dates.isna().sum())
    report.add("dates_parseable", ERROR, unparseable == 0, f"{unparseable} unparseable dates", unparseable)

    month_now = pd.Timestamp(today).to_period("M").to_timestamp()
    future = int((dates > month_now).sum())
    report.add("no_future_dates", ERROR, future == 0, f"{future} rows dated after {month_now:%Y-%m}", future)

    duplicates = int(df.duplicated(["county_fips", "date"]).sum())
    report.add("unique_county_month", ERROR, duplicates == 0, f"{duplicates} duplicate county-month rows", duplicates)

    age = _months_between(latest, month_now)
    report.add(
        "data_freshness", ERROR, age <= v.max_staleness_months,
        f"newest month {latest:%Y-%m} is {age} months old (max {v.max_staleness_months})", age,
    )
    report.add(
        "data_freshness_warning", WARNING, age <= v.warn_staleness_months,
        f"newest month is {age} months old (warn above {v.warn_staleness_months})", age,
    )

    latest_rows = df[dates == latest]
    previous_month = latest - pd.DateOffset(months=1)
    previous_rows = df[dates == previous_month]

    n_states = int(latest_rows["state"].nunique())
    report.add(
        "states_in_latest_month", ERROR, n_states >= v.min_states_latest_month,
        f"{n_states} states (min {v.min_states_latest_month})", n_states,
    )

    if len(previous_rows):
        drop = 1 - len(latest_rows) / len(previous_rows)
        report.add(
            "latest_month_row_count", ERROR, drop <= v.max_row_drop_fraction,
            f"{len(latest_rows):,} rows vs {len(previous_rows):,} previous month ({drop:+.1%} drop)", round(drop, 4),
        )

    critical = [c for c in v.critical_columns if c in df.columns]
    missing = latest_rows[critical].isna().mean() if critical else pd.Series(dtype=float)
    too_sparse = missing[missing > v.max_critical_missing_fraction]
    report.add(
        "critical_columns_populated", ERROR, too_sparse.empty,
        "all within limit" if too_sparse.empty
        else f"too sparse in {latest:%Y-%m}: {too_sparse.round(3).to_dict()}",
        missing.round(4).to_dict(),
    )

    values = pd.to_numeric(df[target], errors="coerce").dropna()
    recent = pd.to_numeric(latest_rows[target], errors="coerce").dropna()
    out_of_range = float(((recent < v.target_min) | (recent > v.target_max)).mean()) if len(recent) else 1.0
    report.add(
        "target_in_range", ERROR, out_of_range <= v.max_target_out_of_range_fraction,
        f"{out_of_range:.2%} of latest-month {target} outside "
        f"[{v.target_min:,.0f}, {v.target_max:,.0f}] (max {v.max_target_out_of_range_fraction:.0%})",
        round(out_of_range, 4),
    )
    report.add("target_present", ERROR, len(values) > 0, f"{len(values):,} non-null {target} values", len(values))

    published = target
    if config.features.aggregation == OFFICIAL:
        published = STATE_PRICE
        _check_official_prices(df.assign(date=dates), latest, config, report)

    if len(previous_rows) and published in df:
        state_means = (
            df.assign(_date=dates)[lambda f: f["_date"].isin([previous_month, latest])]
            .groupby(["state", "_date"])[published].mean().unstack("_date")
        )
        if previous_month in state_means and latest in state_means:
            change = (state_means[latest] / state_means[previous_month] - 1).dropna()
            jumps = change[change.abs() > v.warn_state_price_change]
            report.add(
                "state_price_changes", WARNING, jumps.empty,
                "no large month-over-month moves" if jumps.empty
                else f"large moves: {jumps.round(3).to_dict()}",
                jumps.round(4).to_dict(),
            )

    if len(previous_rows):
        feature_columns = [c for c in df.columns if c not in ("date", "county_fips", "state", "city")]
        increase = (latest_rows[feature_columns].isna().mean() - previous_rows[feature_columns].isna().mean())
        jumped = increase[increase > v.warn_missing_increase]
        report.add(
            "missingness_increase", WARNING, jumped.empty,
            "stable" if jumped.empty else f"missing fraction rose sharply: {jumped.round(3).to_dict()}",
            jumped.round(4).to_dict(),
        )

    _check_target_cleaning(df, config, report)

    card = load_card(ModelArtifacts.champion(config).model_card)
    trained_through = (card.get("data") or {}).get("end_date")
    if trained_through:
        is_new = latest > pd.Timestamp(trained_through)
        report.add(
            "new_data_since_champion", WARNING, is_new,
            f"newest month {latest:%Y-%m}; champion trained through {trained_through[:7]}",
            trained_through,
        )
    return report


def _check_official_prices(
    df: pd.DataFrame, latest: pd.Timestamp, config: Config, report: ValidationReport
) -> None:
    """The published prices: every state in the newest month, and the US in every month."""
    absent = [c for c in (STATE_PRICE, US_PRICE) if c not in df.columns]
    if absent:
        report.add("official_prices_present", ERROR, False, f"missing {absent}; run ingest again", absent)
        return
    used = df[df["date"] >= pd.Timestamp(config.features.min_date)]
    newest = used[used["date"] == latest].groupby("state")[STATE_PRICE].first()
    states = newest.index[newest.isna()].tolist()
    us = used.groupby("date")[US_PRICE].first()
    months = [f"{d:%Y-%m}" for d in us.index[us.isna()]]
    problems = [f"no {latest:%Y-%m} price for states {states}"] if states else []
    problems += [f"no US price for {months}"] if months else []
    report.add(
        "official_prices_present", ERROR, not problems,
        "; ".join(problems) or f"US and {len(newest)} states have a {latest:%Y-%m} price", states + months,
    )


def _check_target_cleaning(df: pd.DataFrame, config: Config, report: ValidationReport) -> None:
    """Share of county-month prices the target cleaning rules discard, across all history."""
    rules = target_rules(config)
    if not rules:
        return
    county = prepare_county_frame(df.reset_index(drop=True), config, None)
    if county.empty:
        return
    mask = target_cleaning_mask(county, config.features.target, rules)
    fraction = float(mask.mean())
    limit = config.validation.warn_target_cleaned_fraction
    flagged = float((county["quality_flag"] == 1).mean()) if "quality_flag" in county else 0.0
    report.add(
        "target_cleaning_history", WARNING, fraction <= limit,
        f"{fraction:.1%} of county-month prices removed as implausible or too thin (warn above {limit:.0%}); "
        f"{flagged:.0%} carry Realtor.com's quality flag and are down-weighted",
        {"removed_fraction": round(fraction, 4), "quality_flagged_fraction": round(flagged, 4)},
    )


def _check_model_schema(df: pd.DataFrame, config: Config, report: ValidationReport) -> None:
    """Every covariate the champion model was trained on should still exist in the source data.

    Only blocks the run when that model produces the published forecast.
    """
    champion = ModelArtifacts.champion(config)
    spec_path = champion.feature_spec
    if not spec_path.is_file():
        return
    spec = FeatureSpec.load(spec_path)
    available = set(sanitize_column_names(drop_lag_columns(df)[0].columns))
    missing = sorted(set(spec.impute_columns) - available)
    report.add(
        "champion_features_present", ERROR if is_publishable(load_card(champion.model_card)) else WARNING, not missing,
        "all champion model covariates present" if not missing else f"source data lost columns {missing}",
        missing,
    )


def save_report(report: ValidationReport, config: Config) -> Path:
    tag = report.data_end_date[:7] if report.data_end_date else "unknown"
    path = config.resolve(config.paths.output_dir) / "validation" / f"validation_{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report.to_dict(), indent=2, default=str), encoding="utf-8")
    return path


def validate_or_raise(df: pd.DataFrame, config: Config) -> ValidationReport:
    report = validate_panel(df, config)
    path = save_report(report, config)
    log = logger.info if report.passed else logger.error
    log("%s\nReport: %s", report.summary(), path)
    if not report.passed:
        raise DataValidationError(report)
    return report
