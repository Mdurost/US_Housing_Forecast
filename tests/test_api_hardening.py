import dataclasses
import datetime as dt
import json
import logging

import pytest
from fastapi.testclient import TestClient
from prometheus_client.utils import floatToGoString

from housing_forecast.api import create_app
from housing_forecast.api.observability import JsonFormatter, request_id_var, resolve_request_id
from housing_forecast.api.security import RateLimiter
from housing_forecast.api.settings import ApiSettings, parse_rate


def _client(config, **settings):
    return TestClient(create_app(config, ApiSettings(**settings)))


@pytest.fixture
def client(outputs):
    with _client(outputs) as test_client:
        yield test_client


# ----------------------------------------------------------------- versioning
def test_versioned_routes_and_deprecated_aliases(client):
    versioned = client.get("/v1/forecasts/latest/national")
    assert versioned.status_code == 200 and "Deprecation" not in versioned.headers
    legacy = client.get("/forecasts/latest/national")
    assert legacy.json() == versioned.json()
    assert legacy.headers["Deprecation"] == "true"
    assert legacy.headers["Link"] == '</v1/forecasts/latest/national>; rel="successor-version"'
    assert "Deprecation" not in client.get("/health").headers


def test_openapi_lists_only_versioned_paths(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert paths and all(p.startswith("/v1/") for p in paths)
    assert "/v1/history/{tag}/states" in paths and "/metrics" not in paths


def test_docs_can_be_disabled(outputs):
    with _client(outputs, docs_enabled=False) as client:
        assert client.get("/docs").status_code == 404
        assert client.get("/openapi.json").status_code == 404
        assert client.get("/v1/health").status_code == 200


# ------------------------------------------------------------- health & ready
def test_readiness(client, outputs, config, tmp_path):
    assert client.get("/v1/ready").json()["checks"] == {"champion_model": False, "forecasts": True}
    outputs.resolve(outputs.paths.model_checkpoint).write_bytes(b"ckpt")
    assert client.get("/v1/ready").json() == {"ready": True, "checks": {"champion_model": True, "forecasts": True}}
    empty_project = dataclasses.replace(config, project_root=tmp_path / "empty")
    with _client(empty_project) as empty:
        response = empty.get("/ready")
        assert response.status_code == 503
        assert response.json()["checks"] == {"champion_model": False, "forecasts": False}


# -------------------------------------------------------------------- history
def test_history_endpoints(client):
    rows = client.get("/v1/history/latest/states", params={"state": "CA", "months": 3}).json()["rows"]
    assert [r["date"] for r in rows] == ["2026-05-01", "2026-06-01", "2026-07-01"]
    assert {r["state"] for r in rows} == {"ca"}
    national = client.get("/v1/history/2026-07/national", params={"months": 1}).json()
    assert national["rows"] == [{"date": "2026-07-01", "median_listing_price": 2.23}]  # mean of ca 1.23, tx 3.23
    assert client.get("/v1/history/2026-06/states").status_code == 404
    assert client.get("/v1/history/latest/states", params={"months": 0}).status_code == 422


# ----------------------------------------------------------- request IDs/logs
def test_request_id_generated_reused_and_sanitized(client):
    generated = client.get("/v1/health").headers["X-Request-ID"]
    assert len(generated) == 32
    assert client.get("/v1/health", headers={"X-Request-ID": "abc-123"}).headers["X-Request-ID"] == "abc-123"
    injected = client.get("/v1/health", headers={"X-Request-ID": "bad id\nINFO fake"}).headers["X-Request-ID"]
    assert injected != "bad id\nINFO fake" and len(injected) == 32
    assert resolve_request_id("x" * 65) != "x" * 65


def test_json_log_formatter_includes_request_id_and_extras():
    token = request_id_var.set("req-1")
    try:
        record = logging.LogRecord("housing_forecast.api.access", logging.INFO, __file__, 1, "GET %s", ("/x",), None)
        record.status = 200
        payload = json.loads(JsonFormatter().format(record))
    finally:
        request_id_var.reset(token)
    assert payload["message"] == "GET /x"
    assert payload["request_id"] == "req-1" and payload["status"] == 200 and payload["level"] == "INFO"


def test_access_log_records_route_template(client, caplog):
    with caplog.at_level(logging.INFO, logger="housing_forecast.api.access"):
        client.get("/v1/forecasts/2026-07/states", params={"state": "ca"})
    record = next(r for r in caplog.records if r.name == "housing_forecast.api.access")
    assert record.route == "/v1/forecasts/{tag}/states" and record.status == 200
    assert record.duration_ms >= 0


# ------------------------------------------------------------ error handling
def test_unhandled_errors_return_safe_500(outputs, caplog):
    app = create_app(outputs, ApiSettings())

    @app.get("/v1/boom")
    def boom():
        raise RuntimeError("secret internals")

    with TestClient(app) as client, caplog.at_level(logging.ERROR):
        response = client.get("/v1/boom")
    assert response.status_code == 500
    body = response.json()
    assert body["detail"] == "Internal server error" and "secret" not in response.text
    assert body["request_id"] == response.headers["X-Request-ID"]
    assert any("secret internals" in (r.exc_text or "") or r.exc_info for r in caplog.records)


# ------------------------------------------------------------------ security
def test_security_headers(client):
    headers = client.get("/v1/health").headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert headers["Content-Security-Policy"].startswith("default-src 'none'")
    assert "Content-Security-Policy" not in client.get("/docs").headers  # Swagger UI needs its CDN assets
    assert "server" not in {k.lower() for k in client.get("/v1/health").headers if k.lower() == "server"}


def test_cors_only_for_configured_origins(outputs):
    with _client(outputs, cors_origins=["https://dash.example.com"]) as client:
        ok = client.options("/v1/forecasts", headers={"Origin": "https://dash.example.com",
                                                      "Access-Control-Request-Method": "GET"})
        assert ok.headers["access-control-allow-origin"] == "https://dash.example.com"
        bad = client.get("/v1/forecasts", headers={"Origin": "https://evil.example.com"})
        assert "access-control-allow-origin" not in bad.headers
    with _client(outputs) as client:  # CORS disabled by default
        assert "access-control-allow-origin" not in client.get(
            "/v1/forecasts", headers={"Origin": "https://dash.example.com"}).headers


def test_gzip_for_large_responses(client):
    response = client.get("/openapi.json", headers={"Accept-Encoding": "gzip"})
    assert response.headers["content-encoding"] == "gzip"


# --------------------------------------------------------------- rate limits
def test_rate_limits_per_bucket(outputs):
    with _client(outputs, rate_limit=(3, 60.0), pipeline_rate_limit=(1, 60.0), api_key="k") as client:
        statuses = [client.get("/v1/forecasts").status_code for _ in range(4)]
        assert statuses == [200, 200, 200, 429]
        limited = client.get("/forecasts")  # aliases share the bucket
        assert limited.status_code == 429 and int(limited.headers["Retry-After"]) >= 1
        assert limited.headers["X-RateLimit-Remaining"] == "0"
        assert all(client.get("/v1/health").status_code == 200 for _ in range(5))  # infra paths exempt
        # Pipeline bucket is separate and stricter; it applies before authentication.
        assert client.get("/v1/pipeline/runs", headers={"X-API-Key": "wrong"}).status_code == 401
        assert client.get("/v1/pipeline/runs", headers={"X-API-Key": "wrong"}).status_code == 429
        metrics = client.get("/metrics").text
        assert 'http_requests_rate_limited_total{bucket="read"} 2.0' in metrics
        assert 'http_requests_rate_limited_total{bucket="pipeline"} 1.0' in metrics
        assert 'http_requests_total{method="GET",route="rate_limited",status="429"} 3.0' in metrics


def test_rate_limit_can_be_disabled(outputs):
    with _client(outputs, rate_limit=None) as client:
        assert all(client.get("/v1/forecasts").status_code == 200 for _ in range(200))


def test_rate_limiter_sliding_window_and_eviction():
    now = [0.0]
    limiter = RateLimiter(max_keys=4, clock=lambda: now[0])
    assert [limiter.hit("b", "c", 2, 10)[0] for _ in range(3)] == [True, True, False]
    assert limiter.hit("b", "c", 2, 10)[2] == 10
    now[0] = 10.5
    assert limiter.hit("b", "c", 2, 10) == (True, 1, 0)
    for i in range(10):
        limiter.hit("b", f"client-{i}", 2, 10)
    assert len(limiter._hits) <= 4


@pytest.mark.parametrize(
    "value, expected",
    [("120/minute", (120, 60.0)), ("5/s", (5, 1.0)), ("1000/hour", (1000, 3600.0)), ("off", None), ("0", None),
     (None, (120, 60.0))],
)
def test_parse_rate(value, expected):
    assert parse_rate(value, "120/minute") == expected


@pytest.mark.parametrize("value", ["fast", "10/day", "-1/minute", "0/minute"])
def test_parse_rate_rejects_invalid(value):
    with pytest.raises(ValueError):
        parse_rate(value, "120/minute")


# ------------------------------------------------------------------- metrics
def test_prometheus_metrics(client):
    client.get("/v1/forecasts/latest/national")
    client.get("/v1/forecasts/1999-01/national")
    text = client.get("/metrics").text
    assert 'http_requests_total{method="GET",route="/v1/forecasts/{tag}/national",status="200"} 1.0' in text
    assert 'http_requests_total{method="GET",route="/v1/forecasts/{tag}/national",status="404"} 1.0' in text
    assert 'http_request_duration_seconds_bucket{le="0.005",method="GET",route="/v1/forecasts/{tag}/national"}' in text
    assert 'housing_forecast_api_info{version="0.1.0"} 1.0' in text
    assert "housing_forecast_available_forecasts 2.0" in text
    july = dt.datetime(2026, 7, 1, tzinfo=dt.timezone.utc).timestamp()
    assert f"housing_forecast_latest_forecast_month_timestamp_seconds {floatToGoString(july)}" in text
    assert "housing_forecast_latest_forecast_generated_timestamp_seconds" in text
    assert 'housing_forecast_champion_info{mlflow_run_id="abc",version="3"} 1.0' in text
    assert "housing_forecast_validation_passed 0.0" in text
    assert "housing_forecast_validation_warnings 1.0" in text
    assert "housing_forecast_accuracy_degraded 0.0" in text
    assert 'housing_forecast_accuracy_mape{window="recent"} 2.1' in text
    assert 'route="unmatched"' not in text


def test_metrics_token(outputs):
    with _client(outputs, metrics_token="s3cret") as client:
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
        assert client.get("/metrics", headers={"Authorization": "Bearer s3cret"}).status_code == 200


def test_metrics_without_outputs(config):
    with _client(config) as client:
        text = client.get("/metrics").text
    assert "housing_forecast_available_forecasts 0.0" in text
    assert "housing_forecast_champion_model_present 0.0" in text
    assert "housing_forecast_validation_passed" not in text
