# Agent guide

Forecasts the median home **listing** price 12 months ahead for the US and each state (50 + DC), and publishes it on a public Streamlit dashboard. [README.md](README.md) is the full reference for commands, API endpoints, validation checks and deployment. This file covers how the pieces fit together and what is easy to break.

## The one thing to know first
Two forecasters compete, and **the simple one is published**:
- **Statistical** (`seasonal.py`, `statistical.py`): recent price level + usual seasonal pattern. This is what users see.
- **TFT neural network** (`train.py`, `modeling.py`, ...): published only if it passes the gate in `promote.py`. `provenance.is_publishable()` decides, from `models/model_card.json`. The committed champion predates the current gate, so it is not published.

To change the live numbers, look at the statistical path, not the TFT.

## Data flow
```text
ingest.py -> clean.build_panel -> validation.py -> data/processed/...csv   (county x month)
                                                        |
                     features.py (state x month; target = Realtor.com's official state price)
                      |                                                    |
     statistical.py (published)                       train.py -> models/candidate/ -> promote.py -> models/
                      |                                                    |
                      +---------------- cli.cmd_predict -------------------+
                                              |
                 <output_dir>/forecasts/*_<YYYY-MM>.csv + forecast_metadata_<YYYY-MM>.json
                                              |
              api/store.py (ForecastStore) -> api/app.py, or dashboard/file_client.py
```
`<YYYY-MM>` is the newest month of **data**, not the month the job ran. `output_dir` is `outputs/` locally (git-ignored) and `published/` in the monthly job (committed, read by the live site).

## Where to make a change
| Task | Start here |
|---|---|
| Forecast method or likely range | `src/housing_forecast/seasonal.py`, `statistical.py`; `statistical:` in the config |
| Data source or merging | `sources:` in the config, `ingest.py`, `clean.py`, `validation.py` |
| Price definition, model features | `features.py` (`aggregate_to_state`, `fit_features`, `FeatureSpec`) |
| TFT training, scoring, promotion | `train.py`, `modeling.py`, `evaluate.py`, `calibration.py`, `backtest.py`, `promote.py` |
| Try a new forecasting method or feature | `experiments/` (see its README); never imported by `src/` |
| Methods on trial, shown beside the published one | `experiments/shadow.py` (saved to `published/shadow/`), `ForecastStore.comparison`, `methods_figure` in `dashboard/charts.py` |
| CLI command | `cli.py` (`cmd_*` and `build_parser`) |
| API endpoint | `api/app.py` (routes), `api/store.py` (file access) |
| Dashboard | `dashboard/views/` (pages), `charts.py`, `common.py` (cached `fetch`, wording, formatting) |
| Monthly publishing | `.github/workflows/update-forecast.yml` |
| Self-hosting | `airflow/dags/`, `docker-compose.yml`, `monitoring/` |

## Commands
Use the virtual environment in `.venv` (Python 3.13). On Windows, from the repository root:
```powershell
.\.venv\Scripts\python.exe -m ruff check src tests dashboard airflow experiments
.\.venv\Scripts\python.exe -m pytest -m "not slow" -q       # about 30 s on CPU
.\.venv\Scripts\python.exe -m pytest -m slow -q             # end-to-end train -> promote -> predict, about 30 s
.\.venv\Scripts\python.exe -m pytest tests/test_statistical.py -q
.\.venv\Scripts\python.exe -m streamlit run dashboard/app.py
```
Run the slow tests after touching the CLI, training, promotion, prediction or tracking. Tests use synthetic data (`raw_panel`, `config` and `outputs` in `tests/conftest.py`) and write to `tmp_path`, so they need no downloads.

To try the published forecast on real data without touching `outputs/` or `published/`, send it to a scratch folder:
```powershell
.\.venv\Scripts\python.exe -m housing_forecast --set paths.output_dir=$env:TEMP/hf --set tracking.enabled=false predict
```
Global options (`--set`, `--config`) go **before** the command.

Don't run these unless asked: `train`, `backtest`, `tune` (slow; want a GPU), `ingest` (downloads, and replaces the processed dataset), `promote` (replaces the champion in `models/`), `run` (does several of these).

## Rules that are easy to break
**No PyTorch on the publishing path.** The monthly job installs only `requirements-publish.txt` (no PyTorch, no MLflow). Modules used by `ingest`, `validate`, `accuracy` and the statistical `predict` must not import them at module level. That covers `cli`, `config`, `ingest`, `clean`, `validation`, `features`, `seasonal`, `statistical`, `calibration`, `tables`, `accuracy`, `provenance` and `tracking`, plus `experiments/shadow.py` and what it imports. LightGBM is installed only in the shadow step, which may fail without stopping the forecast. Import heavy packages inside functions, as `cli.py` and `tracking.py` do. Local tests won't catch a mistake, because PyTorch is installed there.

**The dashboard needs even less.** The live site installs only `dashboard/requirements.txt` and imports `api/store.py`, `config.py` and `provenance.py`. Those three may use only pandas, PyYAML and the standard library, and `api/__init__.py` must keep loading FastAPI lazily.

**If the TFT is ever promoted**, `predict` will need PyTorch, so `update-forecast.yml` and `requirements-publish.txt` must change before that model card is committed.

**No looking ahead.** Anything learned from data uses only what was known at the time:
- Replays in `statistical.py` use prices up to each past date, and only errors already known by then.
- `fit_features` learns dropped columns and medians from training months only. Inference reuses the saved `FeatureSpec`; never refit it.
- The TFT's test year is scored once and never used for tuning, training, early stopping or calibration. `tune` also hides the backtest's test years.

**One price definition at a time.** The default `features.aggregation: official` uses Realtor.com's own medians. `official_state_price` and `official_us_price` are targets, never model inputs. The US price is forecast from its own history, not averaged from states. `listing_weighted` and `mean` remain only so older forecasts and models are scored on the prices they were built on, so don't remove them.

**Forecast files are an interface.** Older files stay readable, so treat new metadata fields as optional. `cmd_predict` writes the state CSV last, because its existence makes the month visible. If you change the format, update `ForecastStore`, both dashboard clients and the `outputs` fixture. After a deployment, `dashboard/fresh_code.py` reloads changed modules in the running app; keep its call in `app.py` above every other `dashboard` import.

**Two dashboard clients, one interface.** `dashboard/api_client.py` (HTTP) and `dashboard/file_client.py` (files) must return the same results for every method the pages call.

**Units.** `seasonal.py` works on log prices shaped months x states. Published files and metrics are in dollars.

## Keep in sync
- **Config:** a new key goes in both `configs/default.yaml` and its dataclass in `config.py`; unknown keys raise an error. A new section also goes in `_SECTIONS`.
- **Pinned versions:** `requirements.txt`, `requirements-publish.txt` and `dashboard/requirements.txt`. Packages only used by experiments go in `experiments/requirements.txt`. PyTorch is also pinned in `Dockerfile`, `airflow/Dockerfile` and `ci.yml`; ruff is also pinned in `ci.yml`. The Prometheus and Alertmanager images are pinned in `docker-compose.yml` and `ci.yml`.
- **Airflow DAG:** `ci.yml` asserts the exact tasks, edges and parameters.
- **README:** update it when commands, checks, endpoints, settings or structure change.

## Files to leave alone
- `published/`: written by the monthly job. Don't edit by hand.
- `models/`: written by `promote`. The checkpoint, feature spec and model card belong together.
- `.env`: real secrets. Don't read or print it; use `.env.example` for the setting names.
- `data/raw/`, `data/processed/`, `outputs/`, `checkpoints/`, `lightning_logs/`, `mlruns/`, `mlflow.db`: large, generated and git-ignored. Exclude them from searches.
- `TFT.ipynb`, `data_sourcing_and_cleaning.ipynb`: exploratory. The package in `src/` is the source of truth.

## Conventions
- Lines up to 110 characters, type hints, `from __future__ import annotations` in package modules, a short docstring per module.
- Comments explain why, not what.
- Exit code 2 means a data or accuracy check failed (`DataValidationError`, `ForecastQualityError`); other errors propagate.
- Dashboard text is for first-time home buyers: plain language, honest about uncertainty, "listing price" rather than "sale price".
