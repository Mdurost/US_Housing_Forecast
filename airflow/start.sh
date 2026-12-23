#!/usr/bin/env bash
# Start Airflow standalone with a known admin login, so the FastAPI service can call the REST API.
set -euo pipefail

python - <<'PY'
import json, os
path = os.environ["AIRFLOW__CORE__SIMPLE_AUTH_MANAGER_PASSWORDS_FILE"]
with open(path, "w") as handle:
    json.dump({os.environ["AIRFLOW_USERNAME"]: os.environ["AIRFLOW_PASSWORD"]}, handle)
PY

# Failure emails: turn the SMTP_* settings into Airflow's smtp_default connection.
if [ -n "${ALERT_EMAIL:-}" ] && [ -n "${SMTP_HOST:-}" ]; then
  AIRFLOW_CONN_SMTP_DEFAULT="$(python - <<'PY'
import json, os
security = os.environ.get("SMTP_SECURITY", "starttls").lower()
port = os.environ.get("SMTP_PORT") or {"ssl": "465", "none": "25"}.get(security, "587")
print(json.dumps({
    "conn_type": "smtp", "host": os.environ["SMTP_HOST"], "port": int(port),
    "login": os.environ.get("SMTP_USER") or None, "password": os.environ.get("SMTP_PASSWORD") or None,
    "extra": {"disable_ssl": security != "ssl", "disable_tls": security != "starttls",
              "from_email": os.environ.get("SMTP_FROM") or os.environ.get("SMTP_USER") or ""},
}))
PY
)"
  export AIRFLOW_CONN_SMTP_DEFAULT
fi

exec airflow standalone
