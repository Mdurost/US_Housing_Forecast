"""Read-only access to pipeline outputs (forecasts, promotion reports, champion model card)."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import pandas as pd

from housing_forecast.config import OFFICIAL, Config
from housing_forecast.provenance import ModelArtifacts, load_card

TAG_PATTERN = re.compile(r"^\d{4}-\d{2}$")
_STATE_FILE = re.compile(r"^state_forecast_(\d{4}-\d{2})\.csv$")
_VALIDATION_FILE = re.compile(r"^validation_(\d{4}-\d{2})\.json$")


class NotFound(LookupError):
    pass


class UnsupportedForecast(RuntimeError):
    """The saved forecast uses a format this code doesn't know, usually because the code is outdated."""


class ForecastStore:
    def __init__(self, config: Config):
        self.config = config
        self.forecast_dir = config.resolve(config.paths.output_dir) / "forecasts"
        self.evaluation_dir = config.resolve(config.paths.output_dir) / "evaluation"
        self.validation_dir = config.resolve(config.paths.output_dir) / "validation"
        self.accuracy_dir = config.resolve(config.paths.output_dir) / "accuracy"
        self.shadow_dir = config.resolve(config.paths.output_dir) / "shadow"
        self._cache: dict[Path, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def tags(self) -> list[str]:
        if not self.forecast_dir.is_dir():
            return []
        found = (_STATE_FILE.match(p.name) for p in self.forecast_dir.iterdir())
        return sorted(m.group(1) for m in found if m)

    def resolve_tag(self, tag: str) -> str:
        if tag == "latest":
            tags = self.tags()
            if not tags:
                raise NotFound("No forecasts have been generated yet. Run the pipeline first.")
            return tags[-1]
        if not TAG_PATTERN.match(tag):
            raise NotFound(f"Invalid forecast month {tag!r}; expected YYYY-MM or 'latest'.")
        return tag

    def _cached(self, path: Path, loader) -> Any:
        if not path.is_file():
            raise NotFound(f"{path.name} not found")
        mtime = path.stat().st_mtime
        with self._lock:
            hit = self._cache.get(path)
            if hit and hit[0] == mtime:
                return hit[1]
        value = loader(path)
        with self._lock:
            self._cache[path] = (mtime, value)
        return value

    def _json(self, path: Path) -> dict[str, Any]:
        # Older reports contain bare NaN, which is not valid JSON and breaks API responses.
        def load(p: Path) -> dict[str, Any]:
            return json.loads(p.read_text(encoding="utf-8"), parse_constant=lambda _: None)

        return self._cached(path, load)

    def _frame(self, path: Path) -> pd.DataFrame:
        return self._cached(path, lambda p: pd.read_csv(p, parse_dates=["date"]))

    def national(self, tag: str) -> pd.DataFrame:
        return self._frame(self.forecast_dir / f"national_forecast_{tag}.csv")

    def states(self, tag: str) -> pd.DataFrame:
        return self._frame(self.forecast_dir / f"state_forecast_{tag}.csv")

    def history(self, tag: str, months: int | None = None) -> pd.DataFrame:
        """State prices the forecast was built from, optionally only the newest ``months``."""
        return self._history("state", tag, months)

    def _history(self, level: str, tag: str, months: int | None) -> pd.DataFrame:
        try:
            frame = self._frame(self.forecast_dir / f"{level}_history_{tag}.csv")
        except NotFound as exc:
            raise NotFound(f"No history saved with forecast {tag}; re-run predict.") from exc
        return frame if months is None else frame[frame["date"] > frame["date"].max() - pd.DateOffset(months=months)]

    def national_history(self, tag: str, months: int | None = None) -> pd.DataFrame:
        """National prices the forecast was built from (older ones: states averaged like the forecast)."""
        weighting = self.method(tag).get("national_weighting")
        if weighting == OFFICIAL:
            return self._history("national", tag, months)
        # Guessing would chart history and forecast on different price measures. None = older forecasts.
        if weighting not in (None, "listings", "equal"):
            raise UnsupportedForecast(
                f"Forecast {tag} uses an unknown US price measure {weighting!r}. The app is probably running "
                "older code than its data; restart it."
            )
        frame = self.history(tag, months)
        weights = pd.Series(1.0, index=frame.index)
        if weighting == "listings" and "listing_weight" in frame:
            # The forecast's weights (newest month) for every month, so a changing mix of
            # listings between states doesn't look like a price change.
            newest = frame[frame["date"] == frame["date"].max()].set_index("state")["listing_weight"]
            weights = frame["state"].map(newest)
        totals = pd.DataFrame({
            "date": frame["date"], "value": frame["median_listing_price"] * weights, "weight": weights
        }).groupby("date").sum()
        return (totals["value"] / totals["weight"]).rename("median_listing_price").reset_index()

    def comparison(self, tag: str) -> pd.DataFrame:
        """Forecasts by other methods made in the same month (optional), with the US as state ``us``."""
        return self._frame(self.shadow_dir / f"shadow_forecast_{tag}.csv")

    def comparison_tests(self, tag: str) -> pd.DataFrame:
        """Average % error of those methods and the published one at past forecast dates, by market period."""
        return self._cached(self.shadow_dir / f"shadow_backtest_{tag}.csv", pd.read_csv)

    def comparison_methods(self, tag: str) -> dict[str, Any]:
        """What each of those methods is made of; empty for months saved before this was recorded."""
        try:
            return self._json(self.shadow_dir / f"shadow_methods_{tag}.json")
        except NotFound:
            return {}

    def method(self, tag: str) -> dict[str, Any]:
        """How a forecast was made and tested; empty for forecasts saved before this was recorded."""
        metadata = self.forecast_metadata(tag)
        keys = ("generated_at", "forecaster", "target", "national_weighting", "interval")
        if not any(k in metadata for k in keys[1:]):
            return {}
        return {k: metadata[k] for k in keys if k in metadata}

    def forecast_metadata(self, tag: str) -> dict[str, Any]:
        path = self.forecast_dir / f"forecast_metadata_{tag}.json"
        try:
            return self._json(path)
        except NotFound:
            return {}

    def promotion_report(self, tag: str) -> dict[str, Any]:
        return self._json(self.evaluation_dir / f"promotion_{tag}.json")

    def validation_report(self, tag: str = "latest") -> dict[str, Any]:
        """Report for the dataset ending in ``tag``; ``latest`` is independent of the latest forecast."""
        if tag == "latest":
            files = self.validation_dir.iterdir() if self.validation_dir.is_dir() else []
            tags = sorted(m.group(1) for m in (_VALIDATION_FILE.match(p.name) for p in files) if m)
            if not tags:
                raise NotFound("No data validation report yet.")
            tag = tags[-1]
        return self._json(self.validation_dir / f"validation_{tag}.json")

    def accuracy_summary(self) -> dict[str, Any]:
        return self._json(self.accuracy_dir / "accuracy_summary.json")

    def accuracy_details(self) -> pd.DataFrame:
        return self._frame(self.accuracy_dir / "forecast_accuracy.csv")

    def champion_card(self) -> dict[str, Any]:
        return load_card(ModelArtifacts.champion(self.config).model_card)

    def champion_exists(self) -> bool:
        return ModelArtifacts.champion(self.config).exists()
