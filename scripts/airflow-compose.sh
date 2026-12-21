#!/usr/bin/env bash
set -euo pipefail
export AIRFLOW__CORE__EXECUTOR=SequentialExecutor
if [[ -z "${AIRFLOW_ADMIN_PASSWORD:-}" ]]; then
  echo 'Укажите AIRFLOW_ADMIN_PASSWORD в .env.' >&2; exit 64
fi
scripts/airflow-native.sh db migrate
if ! scripts/airflow-native.sh users list -o json | /opt/ml/bin/python -c 'import json,sys; sys.exit(0 if any(x["username"]=="reviewer" for x in json.load(sys.stdin)) else 1)'; then
  scripts/airflow-native.sh users create --username reviewer --firstname Local --lastname Reviewer --role Admin --email reviewer@localhost --password "$AIRFLOW_ADMIN_PASSWORD"
fi
scripts/airflow-native.sh dags reserialize
scripts/airflow-native.sh scheduler &
SCHED=$!
scripts/airflow-native.sh webserver --port 8080 &
WEB=$!
trap 'kill "$WEB" "$SCHED" 2>/dev/null || true' EXIT
wait -n "$WEB" "$SCHED"
