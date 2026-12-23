#!/bin/sh
# Render alertmanager.yml from the same .env variables Airflow uses for failure emails, then start
# Alertmanager. With ALERT_EMAIL or SMTP_HOST unset, alerts are still visible in the UI but not emailed.
set -eu

CONFIG=/tmp/alertmanager.yml
PASSWORD_FILE=/tmp/smtp_password

# Single-quoted YAML scalar ('' escapes a quote), so values cannot inject YAML.
q() { printf "'%s'" "$(printf '%s' "$1" | sed "s/'/''/g")"; }

cat > "$CONFIG" <<EOF
route:
  receiver: default
  group_by: [alertname]
  group_wait: 30s
  group_interval: 5m
  repeat_interval: 12h
receivers:
  - name: default
EOF

if [ -n "${ALERT_EMAIL:-}" ] && [ -n "${SMTP_HOST:-}" ]; then
  case "${SMTP_SECURITY:-starttls}" in
    ssl) default_port=465; require_tls=false ;;
    none) default_port=25; require_tls=false ;;
    *) default_port=587; require_tls=true ;;
  esac
  umask 077
  printf '%s' "${SMTP_PASSWORD:-}" > "$PASSWORD_FILE"
  {
    echo "    email_configs:"
    for address in $(printf '%s' "$ALERT_EMAIL" | tr ',' ' '); do
      echo "      - to: $(q "$address")"
      echo "        from: $(q "${SMTP_FROM:-${SMTP_USER:-alertmanager@localhost}}")"
      echo "        smarthost: $(q "${SMTP_HOST}:${SMTP_PORT:-$default_port}")"
      if [ -n "${SMTP_USER:-}" ]; then
        echo "        auth_username: $(q "$SMTP_USER")"
        echo "        auth_password_file: $PASSWORD_FILE"
      fi
      echo "        require_tls: $require_tls"
      echo "        send_resolved: true"
      echo "        headers:"
      echo "          Subject: $(q '[housing-forecast] {{ .Status | toUpper }} {{ .CommonLabels.alertname }}')"
    done
  } >> "$CONFIG"
  echo "Alertmanager: emailing alerts to ${ALERT_EMAIL} via ${SMTP_HOST}"
else
  echo "Alertmanager: ALERT_EMAIL/SMTP_HOST not set; alerts are not emailed" >&2
fi

exec /bin/alertmanager --config.file="$CONFIG" --storage.path=/alertmanager "$@"
