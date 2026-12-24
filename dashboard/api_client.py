"""Thin client for the public (read-only) endpoints of the forecast API."""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd


class ApiUnavailable(RuntimeError):
    """The API could not be reached or returned a server error."""


class NotAvailable(LookupError):
    """The requested resource does not exist yet (e.g. no forecasts or reports generated)."""


class ForecastApiClient:
    def __init__(self, base_url: str, timeout: float = 10.0, http: httpx.Client | None = None):
        self._http = http or httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout)
        self.prefix = "/v1"

    def close(self) -> None:
        self._http.close()

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        try:
            response = self._http.get(self.prefix + path, params=params)
        except httpx.HTTPError as exc:
            raise ApiUnavailable(f"Cannot reach the forecast API: {exc}") from exc
        if response.status_code == 404:
            raise NotAvailable(response.json().get("detail", "Not found"))
        if response.status_code == 429:
            raise ApiUnavailable("The forecast API is rate limiting requests; try again in a minute.")
        if response.status_code >= 400:
            raise ApiUnavailable(f"Forecast API error {response.status_code}: {response.text[:200]}")
        return response.json()

    @staticmethod
    def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        if "date" in frame:
            frame["date"] = pd.to_datetime(frame["date"])
        return frame

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def forecast_months(self) -> list[str]:
        return self._get("/forecasts")["available"]

    def national_forecast(self, tag: str) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
        """Rows, the model that made them, and how (weighting, interval calibration)."""
        body = self._get(f"/forecasts/{tag}/national")
        return self._frame(body["rows"]), body["model"], body.get("method") or {}

    def state_forecasts(self, tag: str, states: list[str] | None = None) -> pd.DataFrame:
        params = {"state": states} if states else None
        return self._frame(self._get(f"/forecasts/{tag}/states", params)["rows"])

    def national_history(self, tag: str, months: int = 60) -> pd.DataFrame:
        return self._frame(self._get(f"/history/{tag}/national", {"months": months})["rows"])

    def state_history(self, tag: str, months: int = 60, states: list[str] | None = None) -> pd.DataFrame:
        params: dict[str, Any] = {"months": months}
        if states:
            params["state"] = states
        return self._frame(self._get(f"/history/{tag}/states", params)["rows"])

    def comparison(self, tag: str) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
        """Forecasts by methods still being tested, every method's average error at past dates, and what
        the tested methods are made of (empty if not recorded)."""
        body = self._get(f"/forecasts/{tag}/comparison")
        return self._frame(body["rows"]), pd.DataFrame(body["tests"]), body.get("methods") or {}

    def model(self) -> dict[str, Any]:
        return self._get("/model")

    def validation(self, tag: str = "latest") -> dict[str, Any]:
        return self._get(f"/validation/{tag}")

    def evaluation(self, tag: str = "latest") -> dict[str, Any]:
        return self._get(f"/evaluation/{tag}")

    def accuracy(self) -> dict[str, Any]:
        return self._get("/accuracy")
