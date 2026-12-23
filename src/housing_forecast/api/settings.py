"""Deployment settings for the API, read from environment variables (secrets never live in config)."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

DEFAULT_RATE_LIMIT = "120/minute"
DEFAULT_PIPELINE_RATE_LIMIT = "10/minute"
_WINDOWS = {"s": 1.0, "second": 1.0, "m": 60.0, "minute": 60.0, "h": 3600.0, "hour": 3600.0}
_RATE = re.compile(r"^(\d+)/([a-z]+)$")


def parse_rate(value: str | None, default: str) -> tuple[int, float] | None:
    """Parse ``"120/minute"`` into (requests, window seconds). ``off`` or ``0`` disables the limit."""
    text = (value or default).strip().lower()
    if text in {"off", "0"}:
        return None
    match = _RATE.match(text)
    if not match or match.group(2) not in _WINDOWS or int(match.group(1)) < 1:
        raise ValueError(f"Invalid rate limit {value!r}; expected e.g. '120/minute', '5/s', '1000/hour' or 'off'.")
    return int(match.group(1)), _WINDOWS[match.group(2)]


def _flag(name: str, default: bool) -> bool:
    value = os.environ.get(name, "").strip().lower()
    return default if not value else value in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ApiSettings:
    api_key: str | None = None
    airflow_url: str | None = None
    airflow_username: str | None = None
    airflow_password: str | None = None
    airflow_dag_id: str = "housing_forecast_monthly"
    airflow_timeout_seconds: float = 15.0
    rate_limit: tuple[int, float] | None = (120, 60.0)
    pipeline_rate_limit: tuple[int, float] | None = (10, 60.0)
    cors_origins: list[str] = field(default_factory=list)
    docs_enabled: bool = True
    metrics_token: str | None = None

    @classmethod
    def from_env(cls) -> ApiSettings:
        origins = os.environ.get("HOUSING_FORECAST_CORS_ORIGINS", "")
        return cls(
            api_key=os.environ.get("HOUSING_FORECAST_API_KEY") or None,
            airflow_url=os.environ.get("AIRFLOW_API_URL") or None,
            airflow_username=os.environ.get("AIRFLOW_USERNAME") or None,
            airflow_password=os.environ.get("AIRFLOW_PASSWORD") or None,
            airflow_dag_id=os.environ.get("AIRFLOW_DAG_ID", "housing_forecast_monthly"),
            airflow_timeout_seconds=float(os.environ.get("AIRFLOW_TIMEOUT_SECONDS", "15")),
            rate_limit=parse_rate(os.environ.get("HOUSING_FORECAST_RATE_LIMIT"), DEFAULT_RATE_LIMIT),
            pipeline_rate_limit=parse_rate(
                os.environ.get("HOUSING_FORECAST_PIPELINE_RATE_LIMIT"), DEFAULT_PIPELINE_RATE_LIMIT
            ),
            cors_origins=[o.strip() for o in origins.split(",") if o.strip()],
            docs_enabled=_flag("HOUSING_FORECAST_DOCS_ENABLED", True),
            metrics_token=os.environ.get("HOUSING_FORECAST_METRICS_TOKEN") or None,
        )

    @property
    def airflow_configured(self) -> bool:
        return bool(self.airflow_url and self.airflow_username and self.airflow_password)
