"""FastAPI application exposing forecasts, model provenance, data quality, and Airflow pipeline control."""

# No `from __future__ import annotations`: FastAPI must resolve the dependency aliases
# defined inside create_app() when the routes are declared.
import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated, Any

import pandas as pd
from fastapi import (
    APIRouter,
    Depends,
    FastAPI,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    Response,
    Security,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from housing_forecast import __version__
from housing_forecast.api.airflow_client import AirflowClient, AirflowError
from housing_forecast.api.observability import HttpMetrics, Timer, request_id_var, resolve_request_id
from housing_forecast.api.security import API_CSP, SECURITY_HEADERS, RateLimiter
from housing_forecast.api.settings import ApiSettings
from housing_forecast.api.store import ForecastStore, NotFound, UnsupportedForecast
from housing_forecast.config import Config, load_config

logger = logging.getLogger(__name__)
access_logger = logging.getLogger("housing_forecast.api.access")

API_PREFIX = "/v1"
TagPath = Annotated[str, Path(pattern=r"^(latest|\d{4}-\d{2})$", description="YYYY-MM or 'latest'")]
StateQuery = Annotated[
    list[str] | None,
    Query(description="Filter by state code, e.g. ?state=ca&state=tx", max_length=60),
]
# Paths that are never rate limited or marked deprecated.
_INFRA_PATHS = {"/health", "/ready", "/metrics", f"{API_PREFIX}/health", f"{API_PREFIX}/ready"}
_DOC_PATHS = ("/docs", "/redoc", "/openapi.json")


class HealthResponse(BaseModel):
    status: str
    version: str
    champion_model: bool
    latest_forecast: str | None
    airflow: str


class ReadinessResponse(BaseModel):
    ready: bool
    checks: dict[str, bool]


class ForecastIndex(BaseModel):
    latest: str | None
    available: list[str]


class ForecastResponse(BaseModel):
    forecast_month: str = Field(description="Last month of observed data the forecast starts from (YYYY-MM)")
    model: dict[str, Any] = Field(description="Trained model that produced the forecast (empty if none did)")
    method: dict[str, Any] = Field(default_factory=dict, description="How the forecast was made and its range tested")
    rows: list[dict[str, Any]]


class HistoryResponse(BaseModel):
    forecast_month: str = Field(description="Forecast whose input history this is (YYYY-MM)")
    rows: list[dict[str, Any]]


class ComparisonResponse(BaseModel):
    forecast_month: str = Field(description="Forecast these methods are compared with (YYYY-MM)")
    rows: list[dict[str, Any]] = Field(description="Forecasts by method, state (``us`` = national) and month")
    tests: list[dict[str, Any]] = Field(description="Average % error at past forecast dates, by method and period")
    methods: dict[str, Any] = Field(
        default_factory=dict, description="Forecasts averaged into each method and their weights (empty if not recorded)"
    )


class PipelineRunRequest(BaseModel):
    model_config = {"extra": "forbid"}

    skip_ingest: bool = Field(False, description="Reuse the existing processed dataset instead of downloading")
    force_promote: bool = Field(False, description="Promote the new model even if the gate rejects it")
    note: str | None = Field(None, max_length=500)


class PipelineRun(BaseModel):
    run_id: str
    state: str | None
    run_type: str | None = None
    run_after: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    conf: dict[str, Any] | None = None
    tasks: list[dict[str, Any]] | None = None


def _records(frame: pd.DataFrame, state: list[str] | None = None) -> list[dict[str, Any]]:
    if state:
        frame = frame[frame["state"].isin([s.lower() for s in state])]
    out = frame.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    numeric = out.select_dtypes("number").columns
    out[numeric] = out[numeric].round(2)
    return out.to_dict("records")


def _run(payload: dict[str, Any], tasks: list[dict[str, Any]] | None = None) -> PipelineRun:
    return PipelineRun(
        run_id=payload["dag_run_id"],
        state=payload.get("state"),
        run_type=payload.get("run_type"),
        run_after=payload.get("run_after"),
        start_date=payload.get("start_date"),
        end_date=payload.get("end_date"),
        conf=payload.get("conf"),
        tasks=[
            {k: t.get(k) for k in ("task_id", "state", "try_number", "start_date", "end_date", "duration")}
            for t in tasks
        ]
        if tasks is not None
        else None,
    )


def _route_label(request: Request) -> str:
    """Route template for metrics/logs (bounded label cardinality), e.g. ``/v1/forecasts/{tag}/national``."""
    route = request.scope.get("route")
    template = getattr(route, "path", None)
    if not template:
        return "unmatched"
    # Newer FastAPI mounts included routers, so the template may omit the /v1 prefix.
    if request.url.path.startswith(API_PREFIX + "/") and not template.startswith(API_PREFIX + "/"):
        template = API_PREFIX + template
    return template


def create_app(
    config: Config | None = None,
    settings: ApiSettings | None = None,
    airflow: AirflowClient | None = None,
) -> FastAPI:
    config = config or load_config()
    settings = settings or ApiSettings.from_env()
    store = ForecastStore(config)
    metrics = HttpMetrics(store)
    limiter = RateLimiter()
    if airflow is None and settings.airflow_configured:
        airflow = AirflowClient(
            settings.airflow_url,
            settings.airflow_username,
            settings.airflow_password,
            settings.airflow_dag_id,
            timeout=settings.airflow_timeout_seconds,
        )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if airflow is not None:
            airflow.close()

    docs = settings.docs_enabled
    app = FastAPI(
        title="US Housing Forecast API",
        version=__version__,
        description="12-month state and national median listing price forecasts, how each was made "
        "and tested, model provenance, data quality, and control of the Airflow pipeline that produces them.\n\n"
        f"Use the versioned `{API_PREFIX}/...` paths; unversioned paths are deprecated aliases.",
        lifespan=lifespan,
        docs_url="/docs" if docs else None,
        redoc_url="/redoc" if docs else None,
        openapi_url="/openapi.json" if docs else None,
    )
    router = APIRouter()
    api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)

    def require_api_key(key: Annotated[str | None, Security(api_key_header)]) -> None:
        if not settings.api_key:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Pipeline control is disabled: no API key set.")
        if not key or not secrets.compare_digest(key, settings.api_key):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid or missing X-API-Key header.")

    def require_airflow() -> AirflowClient:
        if airflow is None:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Airflow connection is not configured.")
        return airflow

    AirflowClientDep = Annotated[AirflowClient, Depends(require_airflow)]

    def tag_or_404(tag: str) -> str:
        try:
            return store.resolve_tag(tag)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    def model_info(tag: str) -> dict[str, Any]:
        metadata = store.forecast_metadata(tag)
        if metadata:
            return metadata.get("model", {})
        card = store.champion_card()
        return {k: card.get(k) for k in ("mlflow_run_id", "registered_version", "created_at", "promoted_at")}

    def airflow_error(exc: AirflowError) -> HTTPException:
        code = exc.status_code if exc.status_code in (404, 409, 503) else status.HTTP_502_BAD_GATEWAY
        return HTTPException(code, f"Airflow: {exc.detail}")

    # ---------------------------------------------------------------- middleware
    @app.middleware("http")
    async def observe(request: Request, call_next):
        request_id = resolve_request_id(request.headers.get("x-request-id"))
        token = request_id_var.set(request_id)
        path = request.url.path
        client = request.client.host if request.client else "unknown"
        timer = Timer()
        metrics.in_progress.inc()
        try:
            limited, limit_headers = _rate_limit(path, client)
            if limited is not None:
                response = limited
            else:
                try:
                    response = await call_next(request)
                except Exception:
                    logger.exception("Unhandled error on %s %s", request.method, path)
                    response = JSONResponse(
                        {"detail": "Internal server error", "request_id": request_id},
                        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                    )
            route = "rate_limited" if limited is not None else _route_label(request)
            metrics.observe(request.method, route, response.status_code, timer.seconds)

            response.headers["X-Request-ID"] = request_id
            for name, value in limit_headers.items():
                response.headers[name] = value
            for name, value in SECURITY_HEADERS.items():
                response.headers.setdefault(name, value)
            if not path.startswith(_DOC_PATHS):
                response.headers.setdefault("Content-Security-Policy", API_CSP)
                response.headers.setdefault("Cache-Control", "no-store" if "/pipeline" in path else "no-cache")
            if path not in _INFRA_PATHS and not path.startswith((API_PREFIX + "/", *_DOC_PATHS)) and route not in {"unmatched", "rate_limited"}:
                response.headers["Deprecation"] = "true"
                response.headers["Link"] = f'<{API_PREFIX}{path}>; rel="successor-version"'

            if path != "/metrics":
                log = access_logger.error if response.status_code >= 500 else access_logger.info
                log(
                    "%s %s %s",
                    request.method,
                    path,
                    response.status_code,
                    extra={
                        "method": request.method,
                        "path": path,
                        "route": route,
                        "status": response.status_code,
                        "duration_ms": round(timer.seconds * 1000, 2),
                        "client": client,
                    },
                )
            return response
        finally:
            metrics.in_progress.dec()
            request_id_var.reset(token)

    def _rate_limit(path: str, client: str) -> tuple[JSONResponse | None, dict[str, str]]:
        if path in _INFRA_PATHS or path.startswith(_DOC_PATHS):
            return None, {}
        bucket, rule = (
            ("pipeline", settings.pipeline_rate_limit)
            if path.startswith(("/pipeline", f"{API_PREFIX}/pipeline"))
            else ("read", settings.rate_limit)
        )
        if rule is None:
            return None, {}
        limit, window = rule
        allowed, remaining, retry_after = limiter.hit(bucket, client, limit, window)
        headers = {"X-RateLimit-Limit": str(limit), "X-RateLimit-Remaining": str(remaining)}
        if allowed:
            return None, headers
        metrics.rate_limited.labels(bucket).inc()
        blocked = JSONResponse(
            {"detail": f"Rate limit exceeded ({limit} requests per {int(window)}s). Retry later."},
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            headers={"Retry-After": str(retry_after)},
        )
        return blocked, headers

    app.add_middleware(GZipMiddleware, minimum_size=1024)
    if settings.cors_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=settings.cors_origins,
            allow_methods=["GET", "POST"],
            allow_headers=["X-API-Key", "Content-Type", "X-Request-ID"],
            expose_headers=["X-Request-ID", "Retry-After"],
            max_age=600,
        )

    # ------------------------------------------------------------------- service
    @router.get("/health", response_model=HealthResponse, tags=["service"])
    def health() -> HealthResponse:
        """Liveness: the process is up and serving."""
        tags = store.tags()
        return HealthResponse(
            status="ok",
            version=__version__,
            champion_model=store.champion_exists(),
            latest_forecast=tags[-1] if tags else None,
            airflow="configured" if airflow is not None else "not_configured",
        )

    @router.get(
        "/ready",
        response_model=ReadinessResponse,
        tags=["service"],
        responses={503: {"model": ReadinessResponse, "description": "Not ready to serve forecasts"}},
    )
    def ready(response: Response) -> ReadinessResponse:
        """Readiness: at least one forecast exists. A champion model is optional (statistical forecasts)."""
        checks = {"champion_model": store.champion_exists(), "forecasts": bool(store.tags())}
        is_ready = checks["forecasts"]
        if not is_ready:
            response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
        return ReadinessResponse(ready=is_ready, checks=checks)

    @app.get("/metrics", include_in_schema=False)
    def prometheus_metrics(authorization: Annotated[str | None, Header()] = None) -> Response:
        if settings.metrics_token and not (
            authorization and secrets.compare_digest(authorization, f"Bearer {settings.metrics_token}")
        ):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Metrics require a bearer token.")
        return Response(generate_latest(metrics.registry), media_type=CONTENT_TYPE_LATEST)

    # --------------------------------------------------------------------- model
    @router.get("/model", tags=["model"])
    def champion_model() -> dict[str, Any]:
        """Provenance of the production (champion) model: data, git commit, metrics, MLflow run."""
        card = store.champion_card()
        if not card:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No model card for the champion model.")
        return {k: v for k, v in card.items() if k != "config"}

    @router.get("/evaluation/{tag}", tags=["model"])
    def promotion_report(tag: TagPath) -> dict[str, Any]:
        """Hold-out metrics and the promotion decision recorded for the given data month."""
        tag = tag_or_404(tag)
        try:
            return store.promotion_report(tag)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    # ----------------------------------------------------------------- forecasts
    @router.get("/forecasts", response_model=ForecastIndex, tags=["forecasts"])
    def forecast_index() -> ForecastIndex:
        tags = store.tags()
        return ForecastIndex(latest=tags[-1] if tags else None, available=tags)

    @router.get("/forecasts/{tag}/national", response_model=ForecastResponse, tags=["forecasts"])
    def national_forecast(tag: TagPath) -> ForecastResponse:
        """National forecast (basis in ``method.national_weighting``). ``tag`` is YYYY-MM or ``latest``."""
        tag = tag_or_404(tag)
        try:
            frame = store.national(tag)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        return ForecastResponse(
            forecast_month=tag, model=model_info(tag), method=store.method(tag), rows=_records(frame)
        )

    @router.get("/forecasts/{tag}/states", response_model=ForecastResponse, tags=["forecasts"])
    def state_forecasts(tag: TagPath, state: StateQuery = None) -> ForecastResponse:
        tag = tag_or_404(tag)
        try:
            frame = store.states(tag)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        rows = _records(frame, state)
        if state and not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No forecasts for state(s) {state}.")
        return ForecastResponse(forecast_month=tag, model=model_info(tag), method=store.method(tag), rows=rows)

    @router.get("/forecasts/{tag}/comparison", response_model=ComparisonResponse, tags=["forecasts"])
    def method_comparison(tag: TagPath) -> ComparisonResponse:
        """Forecasts by methods still being tested, beside the published one. Not available for every month."""
        tag = tag_or_404(tag)
        try:
            rows, tests = store.comparison(tag), store.comparison_tests(tag)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No comparison saved with forecast {tag}.") from exc
        return ComparisonResponse(
            forecast_month=tag, rows=_records(rows), tests=tests.to_dict("records"), methods=store.comparison_methods(tag)
        )

    @router.get("/history/{tag}/states", response_model=HistoryResponse, tags=["forecasts"])
    def state_history(
        tag: TagPath,
        state: StateQuery = None,
        months: Annotated[int, Query(ge=1, le=600, description="Most recent N months")] = 60,
    ) -> HistoryResponse:
        """Observed state-level median listing prices the forecast was built from."""
        tag = tag_or_404(tag)
        try:
            frame = store.history(tag, months)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        rows = _records(frame, state)
        if state and not rows:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No history for state(s) {state}.")
        return HistoryResponse(forecast_month=tag, rows=rows)

    @router.get("/history/{tag}/national", response_model=HistoryResponse, tags=["forecasts"])
    def national_history(
        tag: TagPath,
        months: Annotated[int, Query(ge=1, le=600, description="Most recent N months")] = 60,
    ) -> HistoryResponse:
        """Observed national prices the forecast was built from."""
        tag = tag_or_404(tag)
        try:
            national = store.national_history(tag, months)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
        except UnsupportedForecast as exc:
            raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from exc
        return HistoryResponse(forecast_month=tag, rows=_records(national))

    # -------------------------------------------------------------- data quality
    @router.get("/validation/{tag}", tags=["data quality"])
    def validation_report(tag: TagPath) -> dict[str, Any]:
        """Data validation checks for the dataset ending in the given month (``latest`` for newest)."""
        try:
            return store.validation_report(tag)
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc

    @router.get("/accuracy", tags=["data quality"])
    def forecast_accuracy(
        forecast_month: Annotated[
            str | None,
            Query(pattern=r"^\d{4}-\d{2}$", description="Return state-level detail for this forecast month"),
        ] = None,
    ) -> dict[str, Any]:
        """Realized accuracy of past forecasts (MAPE, interval coverage, bias, skill vs naive baselines)."""
        try:
            summary = store.accuracy_summary()
            if forecast_month is None:
                return summary
            details = store.accuracy_details()
        except NotFound as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No accuracy results yet.") from exc
        rows = details[details["forecast_month"] == forecast_month]
        if rows.empty:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No realized actuals for forecast {forecast_month}.")
        keep = ["state", "date", "horizon", "actual", "median_forecast", "q10", "q90", "pct_error", "in_interval"]
        return {
            "forecast_month": forecast_month,
            "metrics": summary["by_forecast_month"].get(forecast_month),
            "rows": _records(rows[[c for c in keep if c in rows.columns]]),
        }

    # ------------------------------------------------------------------ pipeline
    @router.post(
        "/pipeline/runs",
        response_model=PipelineRun,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["pipeline"],
        dependencies=[Depends(require_api_key)],
    )
    def trigger_pipeline(request: PipelineRunRequest, client: AirflowClientDep) -> PipelineRun:
        """Start an ingest -> validate -> train -> promote -> predict run in Airflow."""
        conf = {"skip_ingest": request.skip_ingest, "force_promote": request.force_promote}
        try:
            if client.dag_is_paused():
                raise HTTPException(
                    status.HTTP_409_CONFLICT,
                    f"DAG {client.dag_id} is paused; unpause it in the Airflow UI before triggering runs.",
                )
            payload = client.trigger_run(conf, note=request.note)
        except AirflowError as exc:
            raise airflow_error(exc) from exc
        logger.info("Triggered Airflow run %s", payload.get("dag_run_id"), extra={"conf": conf})
        return _run(payload)

    @router.get(
        "/pipeline/runs",
        response_model=list[PipelineRun],
        tags=["pipeline"],
        dependencies=[Depends(require_api_key)],
    )
    def list_pipeline_runs(
        client: AirflowClientDep,
        limit: Annotated[int, Query(ge=1, le=100)] = 10,
    ) -> list[PipelineRun]:
        try:
            return [_run(run) for run in client.list_runs(limit)]
        except AirflowError as exc:
            raise airflow_error(exc) from exc

    @router.get(
        "/pipeline/runs/{run_id:path}",
        response_model=PipelineRun,
        tags=["pipeline"],
        dependencies=[Depends(require_api_key)],
    )
    def get_pipeline_run(run_id: str, client: AirflowClientDep) -> PipelineRun:
        """Run state plus per-task states."""
        try:
            return _run(client.get_run(run_id), client.task_instances(run_id))
        except AirflowError as exc:
            raise airflow_error(exc) from exc

    app.include_router(router, prefix=API_PREFIX)
    # Unversioned aliases for existing clients; hidden from the docs and marked deprecated.
    app.include_router(router, include_in_schema=False)
    return app
