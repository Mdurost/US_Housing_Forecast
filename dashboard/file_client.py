"""Reads published forecasts straight from files, so the dashboard can be hosted without the API."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pandas as pd

from dashboard.api_client import ApiUnavailable, NotAvailable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from housing_forecast.api.store import ForecastStore, NotFound, UnsupportedForecast
from housing_forecast.config import load_config


class FileForecastClient:
    """Same interface as :class:`dashboard.api_client.ForecastApiClient`, backed by a published folder."""

    def __init__(self, directory: str):
        self._store = ForecastStore(load_config(None, [f"paths.output_dir={Path(directory).as_posix()}"]))

    def _read(self, method: str, *args) -> Any:
        try:
            return getattr(self._store, method)(*args)
        except NotFound as exc:
            raise NotAvailable(str(exc)) from exc
        except UnsupportedForecast as exc:
            raise ApiUnavailable(str(exc)) from exc

    def forecast_months(self) -> list[str]:
        return self._store.tags()

    def national_forecast(self, tag: str) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
        tag = self._read("resolve_tag", tag)
        return self._read("national", tag), self._store.forecast_metadata(tag).get("model", {}), self._store.method(tag)

    def state_forecasts(self, tag: str, states: list[str] | None = None) -> pd.DataFrame:
        frame = self._read("states", self._read("resolve_tag", tag))
        return frame[frame["state"].isin(states)] if states else frame

    def national_history(self, tag: str, months: int = 60) -> pd.DataFrame:
        return self._read("national_history", self._read("resolve_tag", tag), months)

    def state_history(self, tag: str, months: int = 60, states: list[str] | None = None) -> pd.DataFrame:
        frame = self._read("history", self._read("resolve_tag", tag), months)
        return frame[frame["state"].isin(states)] if states else frame

    def comparison(self, tag: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        tag = self._read("resolve_tag", tag)
        forecasts, tests = self._read("comparison", tag), self._read("comparison_tests", tag)
        return forecasts, tests, self._read("comparison_methods", tag)

    def model(self) -> dict[str, Any]:
        card = self._store.champion_card()
        if not card:
            raise NotAvailable("No model card for the champion model.")
        return card

    def validation(self, tag: str = "latest") -> dict[str, Any]:
        return self._read("validation_report", tag)

    def accuracy(self) -> dict[str, Any]:
        return self._read("accuracy_summary")
