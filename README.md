# US Housing Forecast
![CI](https://github.com/Mdurost/US_Housing_Forecast/actions/workflows/ci.yml/badge.svg)
![License](https://img.shields.io/badge/License-MIT-green)

## 🏠 [Open the live dashboard →](https://ushousingforecast-rvkmkjaxaztft9odrqgu4i.streamlit.app/)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://ushousingforecast-rvkmkjaxaztft9odrqgu4i.streamlit.app/)

**See where home listing prices are expected to go over the next 12 months, for the US and every state.** Free, no sign-up, updated monthly. Look up your state, compare up to 8 states side by side, and check how accurate past forecasts have been.

## Motivation
The COVID-19 pandemic introduced significant changes to the U.S. housing market, including shifts in demand, migration patterns, and economic conditions. These changes drove rapid price growth which caused many individuals to feel home ownership is out of reach. 

This project forecasts the median listing price 12 months ahead for every U.S. state, with a tested likely range, to help first time home buyers understand and time their first home purchase. The published forecast is a simple statistical method (recent price level + usual seasonal pattern). A Temporal Fusion Transformer (TFT) trained on housing and economic data competes with it, and replaces it only if it proves more accurate on data it has never seen.

## Data sources
- **Housing Data (Realtor.com Research):**
  - Inventory Core Metrics – Country and State History (the US and state prices that are forecast)
  - Inventory Core Metrics – County History (inputs for the TFT)
  - Inventory Hotness Metrics – County History
  - https://www.realtor.com/research/data/
- **Economic Indicators:**
  - Freddie Mac Primary Mortgage Market Survey (weekly 30-year fixed rates) – https://www.freddiemac.com/pmms
  - FRED: Unemployment rate (`UNRATE`), CPI (`CPIAUCSL`), Building permits (`PERMIT`), Housing starts (`HOUST`) – https://fred.stlouisfed.org
- **Population:**
  - U.S. Census Bureau county population estimates – https://www2.census.gov/programs-surveys/popest/datasets/

## Project structure
```text
US_Housing_Forecast/
├── dashboard/                        # Streamlit app (the live dashboard)
│   ├── app.py                        # Entry point: page setup, sidebar, navigation
│   ├── views/                        # Pages: overview.py, states.py, quality.py, about.py
│   ├── charts.py, common.py          # Plotly figures; cached data access and formatting
│   ├── fresh_code.py                 # Loads new code after an update, without a reboot
│   ├── file_client.py                # Reads published/ (used by the live site)
│   ├── api_client.py                 # Reads the FastAPI service instead (self-hosting)
│   └── requirements.txt, Dockerfile  # Dashboard-only dependencies and image
├── published/                        # Files the live dashboard reads, committed by the monthly job
│   ├── forecasts/                    # State and national forecasts, price history, metadata
│   ├── accuracy/                     # Past forecasts scored against actual prices
│   ├── validation/                   # Data validation reports
│   └── shadow/                       # Two methods on trial, compared with the published forecast
├── src/housing_forecast/             # Forecast pipeline (importable package + CLI)
│   ├── cli.py, __main__.py           # `housing-forecast <command>` / `python -m housing_forecast`
│   ├── config.py                     # Typed YAML config with --set overrides
│   ├── ingest.py, clean.py           # Download sources; merge them into the county x month panel
│   ├── validation.py                 # Data checks run before data is saved or used
│   ├── features.py, dataset.py       # Feature engineering (FeatureSpec); TimeSeriesDataSet / dataloaders
│   ├── seasonal.py, statistical.py   # Published statistical forecast and its replay over past dates
│   ├── modeling.py, train.py, tune.py  # TFT model and trainer; candidate training; Optuna search
│   ├── evaluate.py, backtest.py      # Hold-out metrics vs baselines; rolling-origin TFT backtest
│   ├── calibration.py                # Conformal calibration of the TFT's forecast ranges
│   ├── promote.py                    # Candidate vs champion promotion gate
│   ├── predict.py, tables.py         # 12-month forecasts; shared forecast tables
│   ├── accuracy.py                   # Scores past forecasts against actuals
│   ├── artifacts.py, provenance.py   # Model loading; model file layout and model cards
│   ├── tracking.py                   # MLflow wrapper
│   └── api/                          # FastAPI service (routes, security, observability, Airflow client)
├── experiments/                      # New forecasting methods, scored against the published one
├── tests/                            # pytest suite (unit, API, dashboard, end-to-end smoke tests)
├── configs/default.yaml              # All paths, data sources, and hyperparameters
├── models/
│   ├── tft_housing.ckpt              # Champion TFT
│   ├── feature_spec.json             # Feature state fitted at training time
│   └── model_card.json               # Provenance: data hash, git commit, metrics, MLflow run id
├── data/studies/tft_optuna.db        # Optuna study (SQLite) from hyperparameter tuning
├── airflow/                          # Self-hosting: Airflow image, startup script, monthly DAG (dags/)
├── monitoring/                       # Self-hosting: Prometheus, Alertmanager, Grafana
├── .github/workflows/
│   ├── ci.yml                        # Lint, tests, Docker images, monitoring config, Airflow DAG
│   └── update-forecast.yml           # Monthly job: download, validate, forecast, commit to published/
├── .streamlit/config.toml            # Dashboard theme and server settings
├── data_sourcing_and_cleaning.ipynb  # Exploratory version of the ingest/clean steps
├── TFT.ipynb                         # EDA, interpretation, and plots
├── AGENTS.md                         # Guide for AI coding agents: architecture, rules, commands
├── pyproject.toml                    # Package metadata, dependencies, CLI entry point
├── requirements.txt                  # Pinned, tested versions (installs this package in editable mode)
├── requirements-publish.txt          # The monthly job's few dependencies (no PyTorch)
├── Dockerfile, .dockerignore         # Image for the pipeline + API (CPU default, GPU via build arg)
├── docker-compose.yml, .env.example  # Self-hosted stack and its settings template
└── LICENSE
```

Created locally when you run the pipeline or notebooks, and git-ignored:
```text
├── data/raw/<YYYY-MM-DD>/            # Raw source snapshots written by `ingest`
├── data/processed/                   # Model input written by `ingest`
├── data/studies/optuna_trials/       # Per-trial checkpoints written during tuning
├── models/candidate/                 # Latest trained model awaiting `promote`
├── models/archive/<timestamp>/       # Previous champions, for rollback
├── outputs/                          # Forecasts, evaluation, backtest, validation and accuracy reports
├── mlflow.db, mlruns/                # MLflow tracking store and run artifacts
├── checkpoints/                      # Best epoch from each training run
└── lightning_logs/                   # TensorBoard logs
```

## Results
Average error (MAPE) for state prices 1–12 months ahead, on test years the TFT never saw. Each row covers 3,978 forecasts:

| Data through | **Level + season (published)** | Same month last year | No change | TFT |
|---|---|---|---|---|
| 2026-11 | **1.9%** | 2.2% | 3.0% | 3.5% |
| 2026-08 | **1.8%** | 2.1% | 3.0% | 3.8% |
| 2026-05 | **1.7%** | 2.1% | 3.5% | 3.7% |
| 2026-02 | **1.7%** | 2.1% | 3.7% | 4.3% |

- **Published method:** replayed monthly from 2023-11 to 2026-10 it averages 2.0% error for states, against 2.4% for "same month last year", and is better at all 36 dates. For the US price it averages 0.9%, against 1.1%. Its range held 95% of actual state prices and 89% of US prices (target: at least 80%), so it is on the cautious side. State errors were about 3.5 times larger in the 2021–2022 boom.
- **TFT:** `pytorch-forecasting`, trained at the state level with a 36-month encoder and 12-month forecast horizon. Metrics are computed in dollars after the `log1p` target transform is reversed. It currently loses to every baseline, so it is not published. Its settings were tuned on months that overlap these test years, so its scores are, if anything, flattering.
- **Interpretability:** Encoder/decoder variable importance and temporal attention are plotted via `interpret_output` / `plot_interpretation`, plus prediction-vs-actual charts by variable.
- **Forecasts produced:**
  1. **National** — Realtor.com's US median listing price, forecast from its own history.
  2. **State** — Realtor.com's median for each state, with a likely range.

## Tech Stack
- Python, PyTorch, Lightning, pytorch-forecasting, pytorch-optimizer (Ranger)
- Optuna (TPE sampler + Hyperband pruner) for hyperparameter tuning
- Pandas, NumPy, statsmodels, `holidays`
- Streamlit and Plotly for the dashboard, hosted on Streamlit Community Cloud
- FastAPI, Airflow, Docker, Prometheus and Grafana for optional self-hosting
- GitHub Actions for CI and the monthly forecast update
- Matplotlib, Seaborn, TensorBoard
- MLflow for experiment tracking and the model registry

### Documentation
Tutorial
- https://pytorch-forecasting.readthedocs.io/en/v1.4.0/tutorials/stallion.html <br>

The paper that introduced TFT
- https://arxiv.org/abs/1912.09363

General pytorch loading documentation and second TFT example with darts.
- https://docs.pytorch.org/docs/stable/generated/torch.load.html <br>
- https://unit8co.github.io/darts/examples/13-TFT-examples.html <br>

## Installation

### Clone Repository
```bash
git clone "https://github.com/Mdurost/US_Housing_Forecast.git"
cd US_Housing_Forecast
```

### Create environment
```bash
python -m venv .venv
# source .venv/bin/activate  # Linux/macOS
.venv\Scripts\activate  # Windows
```

### Install dependencies
```bash
pip install -r requirements.txt   # pinned versions + this package (editable)
# or, minimal runtime only:  pip install -e .
# optional extras:            pip install -e ".[tune,notebooks,dev]"
```

For a CUDA build of PyTorch, install it first from the PyTorch index (e.g. `pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128`). A GPU is used automatically when available (`trainer.accelerator: auto`); otherwise the pipeline runs on CPU.

## Usage

### Pipeline (CLI)
```bash
housing-forecast ingest     # download -> validate -> data/processed/...csv (not saved if validation fails)
housing-forecast validate   # validate the processed dataset -> outputs/validation/validation_<YYYY-MM>.json
housing-forecast train      # train a candidate -> models/candidate/ (tracked as an MLflow run)
housing-forecast backtest   # TFT vs baselines at several past dates (slow, use a GPU); needed for promotion
housing-forecast promote    # candidate vs baseline vs champion -> promote if better
housing-forecast evaluate   # hold-out metrics vs baselines -> outputs/evaluation/metrics_<YYYY-MM>.csv
housing-forecast predict    # published forecasts -> outputs/forecasts/{state,national}_forecast_<YYYY-MM>.csv
housing-forecast accuracy   # score past forecasts vs actuals -> outputs/accuracy/
housing-forecast tune       # LR finder + Optuna search (slow) -> outputs/tuning/<study>_best_params.yaml

housing-forecast run                 # ingest -> train -> promote -> predict -> accuracy
housing-forecast run --skip-train    # monthly update without the TFT: about a minute, no GPU
housing-forecast run --skip-ingest   # validate the existing processed dataset instead of downloading
```
`python -m housing_forecast ...` is equivalent. Useful options:
- `--config path/to/config.yaml` to use another config file.
- `--set key.path=value` (repeatable) to override any config value, e.g. `--set trainer.max_epochs=5 --set trainer.accelerator=cpu`.
- `ingest --from-snapshot data/raw/2026-12-23` rebuilds the dataset from a saved snapshot without downloading. Snapshots from before 2026-12-23 lack the official prices and also need `--set features.aggregation=listing_weighted`.
- `ingest --no-validate` saves the dataset even if validation fails (emergency use only).
- `evaluate --candidate` scores the candidate instead of the champion.
- `promote --force` (or `run --force`) promotes even when the gate rejects the candidate.
- `accuracy --no-fail` reports threshold breaches without failing.

`validate` and `accuracy` exit with code **2** when a blocking check fails. In Airflow that fails the task and sends the alert email.

`train` saves a `feature_spec.json` next to the checkpoint. It records the correlated columns that were dropped, the imputation medians, the missingness indicators, and the `time_idx` origin. `evaluate` and `predict` apply that same spec to new data, so inference always matches training. Checkpoints created by the notebooks have no spec, so the spec is refit and checked against the feature list stored in the checkpoint.

### Which prices are forecast
The published prices are Realtor.com's own US and state medians (`features.aggregation: official`). `ingest` adds them to the processed dataset as `official_us_price` and `official_state_price`; they are the target, never a model input.

Earlier forecasts averaged county medians instead. An average of medians isn't a median: it put the US price about 11% too high and some states much further off. Those definitions (`listing_weighted`, `mean`) remain so that older forecasts and models are scored against the prices they were built on. The unweighted average in `TFT.ipynb` is exploratory and shouldn't be read as the US price.

If the TFT is ever published, its US figure is the listing-weighted average of its state forecasts, rescaled to start from the official US price.

### Which forecast is published
`predict` publishes the statistical forecast unless the TFT champion has passed the promotion gate below.
1. **Method:** a seasonally adjusted average of the last 3 months, plus the usual seasonal pattern (half the state's own, half shared by all states). It doesn't extrapolate recent growth.
2. **Monthly check:** every run replays it at 36 past dates against "same month last year", using only data up to each date. If it isn't better on average and at most dates, "same month last year" is published instead.
3. **Likely range:** built from the method's own past errors by horizon and state, then checked the same way. Past dates use today's revised Realtor.com figures.

`forecast_metadata_<YYYY-MM>.json` records the method, its replay results and the tested range coverage. The API returns them under `method`. Settings: `statistical:` in `configs/default.yaml`.

### Data validation
`ingest` validates the new county × month panel **before** writing it, so a broken download never replaces the last good dataset. The Airflow `validate` task re-checks the dataset that `train` will use, including when `skip_ingest=true`. Thresholds are in the `validation:` section of `configs/default.yaml`.

| Check | Severity | Rule (default) |
|---|---|---|
| `required_columns` | error | `date`, `county_fips`, `state`, `median_listing_price` present |
| `champion_features_present` | error if the TFT is published, else warning | every covariate the champion model was trained on still exists in the source data |
| `dates_parseable`, `no_future_dates`, `unique_county_month` | error | valid dates, none after the current month, no duplicate county-months |
| `data_freshness` | error | newest month at most 6 months old (warning above 3) |
| `states_in_latest_month` | error | all 51 states (incl. DC) present |
| `latest_month_row_count` | error | rows drop at most 20% vs the previous month |
| `critical_columns_populated` | error | core Realtor.com columns at most 20% missing in the latest month |
| `target_in_range` | error | at most 1% of latest-month prices outside $10k–$50M |
| `official_prices_present` | error | Realtor.com's price exists for every state in the newest month, and for the US in every month |
| `state_price_changes` | warning | state price moves more than 30% month-over-month |
| `missingness_increase` | warning | a column's missing fraction rises more than 25 points month-over-month |
| `new_data_since_champion` | warning | the newest month is later than the champion's training data |

Some columns are routinely sparse. Census columns lag about a year, and Realtor.com "hotness" columns are about 50% populated; these trigger warnings at most, never errors.

### Forecast accuracy over time
Every `predict` saves a dated forecast. `housing-forecast accuracy` (an Airflow task that runs right after `validate`) joins **all** saved forecasts with the actual state prices that have arrived since. It writes:
- `outputs/accuracy/forecast_accuracy.csv`: one row per state × month forecast, with the actual price, error, % error, whether the actual fell inside the q10–q90 range, the forecast horizon (1–12 months), and the model version that made it.
- `outputs/accuracy/accuracy_summary.json`: MAPE, MAE, bias, range coverage, and skill vs persistence and seasonal-naive. It covers all forecasts, recent ones, each forecast month and each horizon.
- An MLflow run in the `us-housing-tft-monitoring` experiment, with `mape_hNN` per-horizon metrics, so the trend shows up in the MLflow UI.

Forecasts made in the last `accuracy.lookback_months` (12) are checked against thresholds once at least `min_observations` (50) state-months have actuals. The task fails, and an alert email goes out, if they are worse than "same month last year" (`min_skill_vs_seasonal_naive`), range coverage falls below `min_interval_coverage` (65%; the nominal value is 80%), or MAPE exceeds `max_mape` (off by default). Only forecasts by the currently published method raise alerts. Actuals use the latest Realtor.com data, including its revisions to past months.

### Model promotion (candidate → champion)
`train` never overwrites the production model. It trains an *evaluation model* without the newest two years (one year for early stopping and range calibration, one for testing), then refits on all data for deployment, and writes both to `models/candidate/`. `promote` scores the evaluation models of candidate and champion on the newest 12 months, which they never saw. The candidate is promoted only if its MASE (`promotion.metric`):
1. beats the published statistical method (`promotion.baseline_model`, set to `null` to skip),
2. also beats it at 75% or more of the dates in a `backtest` at most 6 months old (`promotion.min_backtest_win_rate`), and
3. beats the champion by at least `promotion.min_improvement` (2%).

On promotion, the previous champion is copied to `models/archive/<timestamp>/`. The candidate files are copied into `models/`, and a new version of the registered model `us-housing-tft` is created in MLflow with the alias `champion`. Every decision, approved or rejected, is written to `outputs/evaluation/promotion_<YYYY-MM>.json`. To roll back, copy an archived folder's files back into `models/`.

> Champions promoted before this gate existed were scored on months they were tuned on. They stay in `models/` but are never published.

### Experiment tracking (MLflow)
Every `train` creates an MLflow run (experiment `us-housing-tft`) containing:
- **Parameters:** the full config, plus the data hash, row count, date range and state count.
- **Tags:** git commit and whether the working tree had uncommitted changes; after `promote`, `promoted` and `promotion_reason`.
- **Metrics:** per-epoch `train_loss_epoch`/`val_loss`, `best_val_loss`, and the hold-out MASE/MAE/RMSE/MAPE for the TFT and the baselines (`holdout_*`).
- **Artifacts:** `model/` (checkpoint, feature spec, model card), `evaluation/` (promotion report), and `forecasts/<YYYY-MM>/` (added by each `predict` run with this model).

Browse and compare runs:
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://localhost:5000
```
Tracking is stored locally in `mlflow.db` + `mlruns/`. To use a shared server, set `MLFLOW_TRACKING_URI` (or `tracking.tracking_uri`). To turn tracking off, use `--set tracking.enabled=false`; the pipeline works the same, but nothing is logged to MLflow.

### Experiments
[`experiments/`](experiments/README.md) scores new forecasting methods, such as LightGBM, against the published one at the same past dates. It holds the results so far and the steps from experiment to published. The two most promising methods also run in **shadow**: the monthly job saves their forecasts to `published/shadow/` and scores them as actual prices arrive. The dashboard compares them with the published forecast, which stays the main one.

### Tests
```bash
pytest               # unit tests + end-to-end smoke tests on synthetic data
pytest -m "not slow" # skip the smoke tests
```

### Continuous integration
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs on every push and on pull requests into `main`:
1. **lint:** `ruff check src tests dashboard airflow experiments`
2. **test:** installs CPU PyTorch plus `requirements.txt` and `experiments/requirements.txt`, then runs the unit tests and the end-to-end smoke tests: train → promote → predict with MLflow tracking, the API, and the dashboard (rendered with Streamlit's `AppTest` against a live API).
3. **docker:** builds the image, then starts the API server inside it read-only and checks `/v1/health`, `/metrics` and `/v1/ready`. This catches missing runtime dependencies.
4. **dashboard:** builds the dashboard image and waits for its health check.
5. **monitoring-config:** validates the Prometheus config and alert rules (`promtool`), the rendered Alertmanager config with and without email (`amtool`), and the Grafana dashboard JSON.
6. **airflow-dag:** builds the Airflow image and checks that the DAG imports and has the expected task graph (ingest → validate → train → promote → predict, plus accuracy).

### Live dashboard: monthly job (GitHub Actions) + hosting (Streamlit Community Cloud)
This is how the [public site](https://ushousingforecast-rvkmkjaxaztft9odrqgu4i.streamlit.app/) runs. There is no server to maintain.

1. [`update-forecast.yml`](.github/workflows/update-forecast.yml) runs on the 10th of each month, with backup runs on the 15th and 20th. It downloads and validates the data, builds the forecast, and commits it to `published/` when there is a new month. It takes a few minutes and needs no secrets.
2. Streamlit Community Cloud hosts `dashboard/app.py` from `main`, reads `published/`, and refreshes when the job commits.

**First-time setup (already done for the live site):** merge to `main`, sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, and create an app with repository `Mdurost/US_Housing_Forecast`, branch `main`, file `dashboard/app.py`, and Python 3.13 under *Advanced settings*.

**When something goes wrong:** a failed run publishes nothing, so the site keeps the last good forecast. Once an update is overdue (after the 20th), the dashboard tells visitors. The job also fails on purpose, after publishing, when the month's data still isn't out by the 20th, when published forecasts turn out worse than the `accuracy:` thresholds, or when the shadow forecasts fail. GitHub emails about failed runs if *Settings → Notifications → Actions* is on for your account.

**After merging a code change:** the app loads the new code by itself the next time someone opens or uses it ([`dashboard/fresh_code.py`](dashboard/fresh_code.py)). If it still shows an error, reboot it at [share.streamlit.io](https://share.streamlit.io) (⋮ → *Reboot*). If the running code doesn't recognise the US price measure in newer files, the dashboard shows an error instead of a chart that mixes two measures.

**Run it by hand:** *Actions → Monthly forecast update → Run workflow*, or locally:
```powershell
python -m housing_forecast --set paths.output_dir=published --set tracking.enabled=false run --skip-train
```

### Optional self-hosting: Airflow + API (FastAPI) + dashboard (Docker)
The live site doesn't use this stack. It is for running everything, including TFT training, on your own server.

`docker compose` runs:

| Service | URL | Role |
|---|---|---|
| `dashboard` | http://localhost:8501 | Public Streamlit dashboard for home buyers (reads the API) |
| `api` | http://localhost:8000/docs | Serves forecasts, history, model and data-quality info; starts and monitors pipeline runs in Airflow |
| `airflow` | http://localhost:8080 | Runs DAG `housing_forecast_monthly` on a schedule (default `0 6 15 * *`: 06:00 UTC on the 15th) |
| `airflow-db` | (internal) | Postgres metadata database for Airflow |
| `prometheus`, `alertmanager`, `grafana` | localhost:9090 / 9093 / 3000 | Optional monitoring (`--profile monitoring`), see [Monitoring](#monitoring) |

```powershell
Copy-Item .env.example .env        # then replace every change-me value
docker compose up -d --build                         # pipeline + API + dashboard
docker compose --profile monitoring up -d --build    # ... plus Prometheus, Alertmanager, Grafana
```
The DAG runs each step as its own Airflow task (`ingest → validate → train → promote → predict`, with `accuracy` running after `validate` alongside training), with its own retries, timeouts and logs. The steps call the `housing-forecast` CLI from a separate Python environment inside the Airflow image, so the pipeline's pinned packages never conflict with Airflow's. Trigger options: `skip_ingest` and `force_promote` (true/false). Only one run executes at a time; later triggers queue behind it.

> **First start:** the DAG is created **paused** (`is_paused_upon_creation=True` and `AIRFLOW__CORE__DAGS_ARE_PAUSED_AT_CREATION=True`), so `docker compose up` doesn't start any runs. While it's paused, `POST /pipeline/runs` returns 409. Unpause it in the Airflow UI when you're ready to go live. On unpause, Airflow immediately runs the most recent missed schedule slot (e.g. the 15th of the current month): a full download, train, promote and predict. To run only on demand, with no schedule and no catch-up run, set `HOUSING_FORECAST_SCHEDULE=none` in `.env`.

**Failure alerts:** when `ALERT_EMAIL` is set in `.env`, any task that still fails after its retries sends an email. It gives the task, run, try number, run options, error, and a link to the Airflow log. Mail goes through the SMTP server configured by `SMTP_HOST`, `SMTP_PORT`, `SMTP_SECURITY` (`starttls`/`ssl`/`none`), `SMTP_USER`, `SMTP_PASSWORD` and `SMTP_FROM`. `airflow/start.sh` turns these into Airflow's `smtp_default` connection. Use an app password or a sending service (Gmail app password, SendGrid, Mailgun, …); never your main account password. After changing these settings, apply them with `docker compose up -d airflow`.

All services share `data/`, `models/`, `outputs/` and `mlruns/` from the host (or from `HOUSING_FORECAST_HOST_DIR`). The API mounts `models/` and `outputs/` read-only.

**API endpoints** (versioned under `/v1`; the old unversioned paths still work but return `Deprecation: true` and a `Link` to the `/v1` path)

| Method & path | Auth | Description |
|---|---|---|
| `GET /v1/health` | — | Liveness: service status, latest forecast month, whether Airflow is configured |
| `GET /v1/ready` | — | Readiness: 200 when at least one forecast exists, otherwise 503. Also reports whether a champion model exists, which is optional |
| `GET /v1/forecasts` | — | Available forecast months |
| `GET /v1/forecasts/{month}/national` | — | National forecast; `{month}` is `YYYY-MM` or `latest` |
| `GET /v1/forecasts/{month}/states?state=ca&state=tx` | — | State forecasts, optionally filtered |
| `GET /v1/forecasts/{month}/comparison` | — | Methods on trial beside the published forecast, and each one's past errors and what it is made of. Only for months with shadow forecasts, which the Docker setup doesn't make |
| `GET /v1/history/{month}/national?months=60` | — | Actual national prices the forecast was built from |
| `GET /v1/history/{month}/states?state=ca&months=60` | — | Actual state prices the forecast was built from |
| `GET /v1/model` | — | Champion model card (data hash, git commit, holdout metrics, MLflow run) |
| `GET /v1/evaluation/{month}` | — | Promotion decision and holdout metrics for that data month |
| `GET /v1/validation/{month}` | — | Data validation report (`latest` for the newest) |
| `GET /v1/accuracy?forecast_month=YYYY-MM` | — | Realized accuracy summary; with `forecast_month`, state-level detail |
| `POST /v1/pipeline/runs` | `X-API-Key` | Start a run: `{"skip_ingest": false, "force_promote": false, "note": "..."}` |
| `GET /v1/pipeline/runs?limit=10` | `X-API-Key` | Recent runs |
| `GET /v1/pipeline/runs/{run_id}` | `X-API-Key` | Run state plus per-task states |
| `GET /metrics` | optional bearer token | Prometheus metrics (not in the OpenAPI docs) |

```powershell
$h = @{ "X-API-Key" = "<HOUSING_FORECAST_API_KEY>" }
Invoke-RestMethod http://localhost:8000/v1/forecasts/latest/national
$run = Invoke-RestMethod -Method Post http://localhost:8000/v1/pipeline/runs -Headers $h -ContentType application/json -Body '{"skip_ingest": true}'
Invoke-RestMethod "http://localhost:8000/v1/pipeline/runs/$([uri]::EscapeDataString($run.run_id))" -Headers $h
```
- **Security:** the trigger endpoints only accept these true/false options, so callers can't pass shell commands or config overrides. Deployment-level CLI options go in `HOUSING_FORECAST_CLI_ARGS` in `.env`. Without `HOUSING_FORECAST_API_KEY`, the pipeline endpoints return 503.
- **Running the API without Docker:** `housing-forecast serve --port 8000` reads forecasts from the local `outputs/`. Set `AIRFLOW_API_URL`, `AIRFLOW_USERNAME` and `AIRFLOW_PASSWORD` to enable pipeline control. Add `--log-format text` for readable local logs.
- **Forecast files:** each `predict` run also writes `outputs/forecasts/forecast_metadata_<YYYY-MM>.json` (which model produced the forecast), and `state_history_<YYYY-MM>.csv` and `national_history_<YYYY-MM>.csv` (the actual prices behind the `/v1/history` endpoints and the dashboard charts).

### API hardening
| Feature | Behaviour | Setting (`.env`) |
|---|---|---|
| Rate limiting | Per client IP, sliding window; returns 429 with `Retry-After`; every response carries `X-RateLimit-Limit`/`-Remaining`. `/health`, `/ready` and `/metrics` are exempt. The pipeline bucket is checked **before** authentication, which slows API-key guessing. | `HOUSING_FORECAST_RATE_LIMIT` (default `120/minute`), `HOUSING_FORECAST_PIPELINE_RATE_LIMIT` (`10/minute`); `off` disables |
| Client IP behind a proxy | `X-Forwarded-For` is trusted only from listed proxy IPs, so callers can't spoof their IP | `FORWARDED_ALLOW_IPS` (default `127.0.0.1`) |
| Request IDs | Every response has `X-Request-ID` (a valid upstream ID is reused; anything else is replaced, preventing log injection). It appears in every log line and in 500 responses. | — |
| Structured logs | One JSON object per line: timestamp, level, logger, request ID, method, path, route template, status, duration (ms), client | `LOG_FORMAT=json` / `text` |
| Safe errors | Unhandled exceptions are logged with a traceback but return only `{"detail": "Internal server error", "request_id": ...}` | — |
| Security headers | `nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, a restrictive CSP, and no `Server` header | — |
| CORS | Off by default; enable only for specific browser origins | `HOUSING_FORECAST_CORS_ORIGINS` |
| Docs | `/docs`, `/redoc` and `/openapi.json` can be turned off | `HOUSING_FORECAST_DOCS_ENABLED=false` |
| Metrics access | Optionally require `Authorization: Bearer <token>` on `/metrics` | `HOUSING_FORECAST_METRICS_TOKEN` |
| Containers | API and dashboard run as non-root users with read-only filesystems, `no-new-privileges`, and CPU/memory limits | `docker-compose.yml` |

Rate-limit state lives in memory in each API process. If you run several API replicas, enforce the limit at the gateway or reverse proxy, or use a shared store such as Redis.

### Monitoring
`docker compose --profile monitoring up -d` adds three services, reachable from **localhost only**:
- **Prometheus** (http://localhost:9090) scrapes the API every 15 s and keeps 30 days of data. It collects HTTP metrics (`http_requests_total`, a `http_request_duration_seconds` histogram by route template, in-flight requests, and rate-limited requests). It also collects **pipeline health** read from the output files: forecast age, champion model version, validation result and warnings, and realized MAPE, coverage and bias.
- **Alertmanager** (http://localhost:9093) emails alerts to the `ALERT_EMAIL` address through the same `SMTP_*` settings Airflow uses, including a follow-up email when an alert **resolves**.
- **Grafana** (http://localhost:3000, user `admin`, password `GRAFANA_ADMIN_PASSWORD`) ships a pre-built **Housing Forecast – API & Pipeline** dashboard. Grafana refuses to start without that password.

Alert rules ([`monitoring/prometheus/alerts.yml`](monitoring/prometheus/alerts.yml)):

| Alert | Fires when |
|---|---|
| `HousingForecastApiDown` | the API can't be scraped for 2 minutes |
| `HousingForecastApiHighErrorRate` | more than 5% of requests are 5xx for 10 minutes |
| `HousingForecastApiSlow` | p95 latency is above 1 s for 10 minutes |
| `HousingForecastApiRateLimiting` | more than 1 request/s is rejected for 15 minutes |
| `HousingForecastStale` | the latest forecast is more than 40 days old (a monthly run was missed) |
| `HousingForecastNoChampionModel` | no TFT model exists (the statistical forecast is still published) |
| `HousingForecastDataValidationFailed` | the latest data validation failed |
| `HousingForecastAccuracyDegraded` | realized accuracy breached its thresholds |

### Dashboard
A public, read-only [Streamlit](https://streamlit.io) app for first-time home buyers, live at **<https://ushousingforecast-rvkmkjaxaztft9odrqgu4i.streamlit.app/>**. It reads the files in `published/`, or the API when `HOUSING_FORECAST_API_URL` is set, so it needs no PyTorch and no secrets. Pages:
- **Overview:** typical US listing price today vs. in 12 months, an 80% likely range, a plain-language summary, a history-plus-forecast chart, a single-state lookup, a comparison with two methods on trial (the machine-learning one is labelled with its mix), a US map of expected changes by state, and the biggest expected increases and decreases.
- **Compare states:** choose up to 8 states to compare on one chart; per-state charts with ranges; a table of all states; CSV download.
- **Model & data quality:** model version and holdout accuracy, how accurate past forecasts have been (average error by months ahead, range coverage, bias), and the latest data checks.
- **About:** method, how to read the range, limitations and disclaimer.

Run it locally:
```powershell
streamlit run dashboard/app.py      # http://localhost:8501, reads published/
$env:HOUSING_FORECAST_API_URL = "http://localhost:8000"   # optional: read from a running API instead
```
Data is cached for `DASHBOARD_CACHE_TTL` seconds (default 300), shared across all visitors. That keeps the dashboard well inside the API rate limit; **Refresh data** in the sidebar clears the cache.

### Docker
The image packages the CLI with CPU PyTorch by default. Data, models, outputs and the MLflow store are mounted from the host, so results persist after the container exits.
```powershell
docker build -t housing-forecast:cpu .

docker run --rm `
  -v "${PWD}/data:/app/data" -v "${PWD}/models:/app/models" `
  -v "${PWD}/outputs:/app/outputs" -v "${PWD}/mlruns:/app/mlruns" `
  housing-forecast:cpu run --skip-ingest
```
Any CLI command or `--set` override works after the image name, e.g. `housing-forecast:cpu predict` or `housing-forecast:cpu --set trainer.max_epochs=5 train`.

- **MLflow store:** containers log to `mlruns/mlflow.db` (via `MLFLOW_TRACKING_URI`). This is separate from the local `mlflow.db`, because the stored artifact paths point inside the container. To browse container runs:
  ```powershell
  docker run --rm -p 5000:5000 -v "${PWD}/mlruns:/app/mlruns" --entrypoint mlflow housing-forecast:cpu `
    ui --host 0.0.0.0 --backend-store-uri sqlite:////app/mlruns/mlflow.db
  ```
- **GPU:** build with `--build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128 -t housing-forecast:gpu`, then run with `--gpus all`. This requires Docker Desktop with WSL2 GPU support, or the NVIDIA Container Toolkit on Linux.
- **Linux hosts:** the container runs as UID 1000. Add `--user "$(id -u):$(id -g)"` if the mounted folders belong to a different user.
- **GPU-trained models on CPU:** checkpoints trained on a GPU load fine on CPU-only machines such as Docker or CI. `load_model` resets the device recorded in the checkpoint's metric objects.

### Notebooks
The notebooks remain for exploration, interpretation, and plots:
1. **Build the dataset** — `data_sourcing_and_cleaning.ipynb` (exploratory version of `housing-forecast ingest`).
2. **Train / evaluate / forecast** — run `TFT.ipynb` from the top. Sections:
   - *Data Exploration* — missingness by year/state, correlation heatmap, target distribution.
   - *Data cleaning and model prep* — state-level aggregation, `time_idx`, variable classification, causal imputation, `TimeSeriesDataSet` construction.
   - *Training and Tuning* — trainer/callback setup and model definition. The learning-rate finder and Optuna tuning cells are **raw cells** (toggled off) because they are slow (tuning ran ~6 h); convert them to code cells to re-run.
   - *Train model* — `trainer.fit`, restores the best checkpoint and copies it to `models/tft_housing.ckpt`.
   - *Load model from checkpoint* — reload `models/tft_housing.ckpt` to skip training. A temporary `torch.load(weights_only=False)` patch is applied for compatibility with newer PyTorch versions.
   - *Baselines & interpretation* — metric table vs. naive baselines, variable importance, attention plots.
   - *Forecasting* — builds the encoder/decoder frame for the next 12 months and plots national and state forecasts. Edit `states_to_plot` to change the states shown.

## Methodology

### Data preprocessing (`TFT.ipynb`)
- Drop rows with a missing target (`median_listing_price`) and restrict to **2018‑01 onward** where features are dense.
- Drop lag features (`*_mm_*`, `*_yy_*`) — TFT learns temporal dependence directly.
- Add a monthly **US holiday indicator** (`is_holiday`) and `year` / `month` columns; sanitize column names; drop identifier columns (`county_fips`, `city`, `county_name`, `cbsa_code`, `cbsa_title`).
- Remove **highly correlated numeric features** (|ρ| > 0.90, dropping the member with the higher mean absolute correlation) to reduce noise and improve interpretability.
- Aggregate county rows to the **state × month** level (mean for numerics, max for categoricals).
- Build `time_idx` (months since first observation); training cutoff is the last 12 months held out for validation.

### Imputation
Causal, leakage-free imputation of covariates:
- `_was_missing` indicator columns are created for any covariate with ≥ 1% missingness and fed to the model as observed reals.
- Intermittent gaps are forward-filled **within state** only.
- Leading gaps are filled with **training-period medians**.
- The target is asserted to be unchanged by imputation.

### Feature classification
| Role | Variables |
|---|---|
| Static categorical | `state` |
| Time-varying known categorical | `month`, `is_holiday` |
| Time-varying known real | `time_idx` |
| Time-varying unknown real | `median_listing_price` (target) + all remaining numeric covariates + `_was_missing` indicators |

Target normalisation: `GroupNormalizer(groups=["state"], transformation="log1p")`.

### Model choice
TFT was chosen because it natively handles multiple series (states), static and time-varying covariates, built-in variable selection, multi-horizon quantile forecasts, and provides attention-based interpretability.

### Training strategy
- `QuantileLoss` (quantiles 0.02–0.98) with the **Ranger** optimizer and `reduce_on_plateau_patience=4`.
- Early stopping on `val_loss` (patience 10, `min_delta=1e-4`); `ModelCheckpoint` keeps only the best epoch.
- Hyperparameters were selected with Optuna (`TPESampler`, `HyperbandPruner`, 40 epochs/trial, up to 100 trials / 6 h) seeded by a Lightning learning-rate finder. Study `tft_housing_v2` is persisted in `data/studies/tft_optuna.db`; the location is defined once via `OPTUNA_STORAGE` in the seed cell and shared by the tuning and review cells.
- That study compared settings on the newest 12 months at the time, which overlap the test years above. `housing-forecast tune` now hides every month that `train` and `backtest` score (the newest 21 by default) and compares settings on the 12 months before them. It starts a new study, `tft_housing_v3`, and refuses to resume one that used different months. Until the TFT is re-tuned, its settings are still the old ones.
- Random seeds fixed to `1` across Python, NumPy, PyTorch, and Lightning.

## Configuration / Parameters
All settings live in [`configs/default.yaml`](configs/default.yaml) (paths, source URLs, feature settings, dataset, model, trainer, and tuning). Override any value with `--set`, or copy the file and pass `--config`. Key values:

| Parameter | Config key | Value |
|---|---|---|
| `max_encoder_length` / `min_encoder_length` | `dataset.*` | 36 / 18 months |
| `max_prediction_length` | `dataset.max_prediction_length` | 12 months |
| `hidden_size` | `model.hidden_size` | 70 |
| `hidden_continuous_size` | `model.hidden_continuous_size` | 48 |
| `attention_head_size` | `model.attention_head_size` | 1 |
| `dropout` | `model.dropout` | 0.2336 |
| `learning_rate` | `model.learning_rate` | 2.34e‑4 |
| `gradient_clip_val` | `trainer.gradient_clip_val` | 0.1576 |
| `max_epochs` / `limit_train_batches` | `trainer.*` | 100 / 50 |
| `batch_size` (train / val) | `dataset.batch_size` (× `val_batch_size_multiplier`) | 128 / 1280 |
| `corr_threshold` | `features.corr_threshold` | 0.90 |
| `missing_indicator_threshold` | `features.missing_indicator_threshold` | 0.01 |
| `seed` | `seed` | 1 |

After tuning, copy the values from `outputs/tuning/<study>_best_params.yaml` into the `model` / `trainer` sections.

**Known data note:** the original cleaning notebook unintentionally dropped FRED housing starts (`HOUST`). The current model was trained without them, so `ingest.include_housing_starts` defaults to `false`. To add them, set it to `true`, then re-run `ingest` and `train`.

## Future Improvements
- County-level forecasts via proportional disaggregation of state forecasts
- Specify future covariates explicitly instead of forward-filling the last known values in the decoder
- Add more features and improve model accuracy
- Region level predictions for migration patterns