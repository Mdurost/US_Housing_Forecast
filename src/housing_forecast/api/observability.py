"""Observability for the API: structured JSON logs, request IDs, and Prometheus metrics."""

from __future__ import annotations

import contextvars
import datetime as dt
import json
import logging
import re
import time
import traceback
import uuid
from collections.abc import Iterable
from typing import Any

from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
from prometheus_client.core import GaugeMetricFamily
from prometheus_client.registry import Collector

from housing_forecast import __version__
from housing_forecast.api.store import ForecastStore, NotFound

request_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("request_id", default=None)
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
_STANDARD_ATTRS = set(vars(logging.makeLogRecord({}))) | {"message", "asctime"}


def resolve_request_id(incoming: str | None) -> str:
    """Reuse a well-formed upstream ``X-Request-ID``; otherwise generate one (prevents log injection)."""
    return incoming if incoming and _REQUEST_ID.match(incoming) else uuid.uuid4().hex


class JsonFormatter(logging.Formatter):
    """One JSON object per line, including the current request ID and any ``extra=`` fields."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": dt.datetime.fromtimestamp(record.created, dt.timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        request_id = request_id_var.get()
        if request_id:
            payload["request_id"] = request_id
        for key, value in vars(record).items():
            if key not in _STANDARD_ATTRS and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exception"] = "".join(traceback.format_exception(*record.exc_info)).strip()
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", fmt: str = "json") -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(
        JsonFormatter() if fmt == "json" else logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s")
    )
    root = logging.getLogger()
    root.handlers[:] = [handler]
    root.setLevel(level.upper())
    # Our middleware writes the access log (with request IDs and route templates) instead.
    logging.getLogger("uvicorn.access").disabled = True
    for name in ("uvicorn", "uvicorn.error"):
        logging.getLogger(name).handlers[:] = []
        logging.getLogger(name).propagate = True


class HttpMetrics:
    """Per-app Prometheus registry (a fresh one per create_app keeps tests isolated)."""

    def __init__(self, store: ForecastStore):
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "http_requests_total", "HTTP requests", ["method", "route", "status"], registry=self.registry
        )
        self.latency = Histogram(
            "http_request_duration_seconds",
            "HTTP request latency",
            ["method", "route"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0),
            registry=self.registry,
        )
        self.in_progress = Gauge("http_requests_in_progress", "In-flight HTTP requests", registry=self.registry)
        self.rate_limited = Counter(
            "http_requests_rate_limited_total", "Requests rejected by the rate limiter", ["bucket"],
            registry=self.registry,
        )
        Gauge("housing_forecast_api_info", "API build information", ["version"], registry=self.registry).labels(
            version=__version__
        ).set(1)
        self.registry.register(PipelineCollector(store))

    def observe(self, method: str, route: str, status: int, seconds: float) -> None:
        self.requests.labels(method, route, str(status)).inc()
        self.latency.labels(method, route).observe(seconds)


def _month_ts(tag: str) -> float:
    return dt.datetime.strptime(tag + "-01", "%Y-%m-%d").replace(tzinfo=dt.timezone.utc).timestamp()


def _iso_ts(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return dt.datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


class PipelineCollector(Collector):
    """Pipeline health read from the output files at scrape time (no background polling)."""

    def __init__(self, store: ForecastStore):
        self.store = store

    def collect(self) -> Iterable[GaugeMetricFamily]:
        tags = self.store.tags()
        yield _gauge("housing_forecast_available_forecasts", "Number of saved forecast months", len(tags))
        if tags:
            yield _gauge(
                "housing_forecast_latest_forecast_month_timestamp_seconds",
                "Start of the latest forecast's data month (unix seconds)", _month_ts(tags[-1]),
            )
            generated = _iso_ts(self.store.forecast_metadata(tags[-1]).get("generated_at"))
            if generated:
                yield _gauge(
                    "housing_forecast_latest_forecast_generated_timestamp_seconds",
                    "When the latest forecast was generated (unix seconds)", generated,
                )

        card = self.store.champion_card()
        yield _gauge("housing_forecast_champion_model_present", "1 if a champion model exists",
                     int(self.store.champion_exists()))
        if card:
            info = GaugeMetricFamily(
                "housing_forecast_champion_info", "Champion model identity", labels=["version", "mlflow_run_id"]
            )
            info.add_metric([str(card.get("registered_version") or ""), str(card.get("mlflow_run_id") or "")], 1)
            yield info
            promoted = _iso_ts(card.get("promoted_at"))
            if promoted:
                yield _gauge("housing_forecast_champion_promoted_timestamp_seconds",
                             "When the champion was promoted (unix seconds)", promoted)

        try:
            report = self.store.validation_report("latest")
        except NotFound:
            report = None
        if report:
            yield _gauge("housing_forecast_validation_passed", "1 if the latest data validation passed",
                         int(report.get("status") == "passed"))
            yield _gauge("housing_forecast_validation_warnings", "Warnings in the latest data validation",
                         report.get("warnings", 0))

        try:
            summary = self.store.accuracy_summary()
        except NotFound:
            summary = None
        if summary and summary.get("status") != "no_data":
            yield _gauge("housing_forecast_accuracy_degraded", "1 if realized accuracy breached thresholds",
                         int(summary.get("status") == "degraded"))
            for metric, help_text in (("mape", "Realized MAPE (percent)"),
                                      ("interval_coverage", "Share of actuals inside the q10-q90 interval"),
                                      ("bias_pct", "Mean signed percent error")):
                family = GaugeMetricFamily(f"housing_forecast_accuracy_{metric}", help_text, labels=["window"])
                for window in ("recent", "overall"):
                    value = (summary.get(window) or {}).get(metric)
                    if value is not None:
                        family.add_metric([window], value)
                yield family


def _gauge(name: str, help_text: str, value: float) -> GaugeMetricFamily:
    return GaugeMetricFamily(name, help_text, value=value)


class Timer:
    def __init__(self) -> None:
        self.start = time.perf_counter()

    @property
    def seconds(self) -> float:
        return time.perf_counter() - self.start
