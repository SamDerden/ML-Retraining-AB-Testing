#!/usr/bin/env bash
# Run only in a clean, disposable workspace/CI; it never replaces existing databases.
set -euo pipefail
cd "$(dirname "$0")/.."
export ML_PYTHON="${ML_PYTHON:-$PWD/.ml/bin/python}"
export AIRFLOW_BIN="${AIRFLOW_BIN:-$PWD/.af/bin/airflow}"
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
export AB_DB_PATH="$PWD/runtime/ci-ab.sqlite"
: "${AB_ADMIN_TOKEN:?set AB_ADMIN_TOKEN}"
: "${AB_LOG_SECRET:?set AB_LOG_SECRET}"
mkdir -p runtime reports/metrics
test ! -e "$AB_DB_PATH" && test ! -e runtime/ci-mlflow.sqlite
ML_DIR="$(dirname "$ML_PYTHON")"
"$ML_DIR/mlflow" server --port 5000 --host 127.0.0.1 --workers 2 \
  --backend-store-uri "sqlite:///$PWD/runtime/ci-mlflow.sqlite" \
  --serve-artifacts --artifacts-destination "$PWD/runtime/ci-artifacts" >runtime/ci-mlflow.log 2>&1 &
TRACKER=$!
API=''
trap 'for pid in "$API" "$TRACKER"; do if [ -n "$pid" ]; then kill "$pid" 2>/dev/null || true; fi; done' EXIT
wait_http() {
  for _ in {1..100}; do if curl -fsS "$1" >/dev/null 2>&1; then return; fi; sleep 1; done
  echo "Service unavailable: $1" >&2; return 1
}
wait_http http://127.0.0.1:5000/health
"$ML_PYTHON" -m pytest -q
"$ML_PYTHON" -m src.data
"$ML_PYTHON" -m scripts.plot_drift
"$ML_PYTHON" -m src.training baseline
scripts/airflow-native.sh db migrate
scripts/airflow-native.sh dags list-import-errors -o json | tee runtime/ci-dag-import.json
"$ML_PYTHON" -c 'import json; assert json.load(open("runtime/ci-dag-import.json")) == []'
scripts/airflow-native.sh dags test credit_retraining_ab 2025-11-20T00:00:00+00:00 --conf '{"scenario":"control"}' >runtime/ci-control.log 2>&1
grep 'Skipping tasks.*retrain_candidate' runtime/ci-control.log
scripts/airflow-native.sh dags test credit_retraining_ab 2025-11-21T00:00:00+00:00 --conf '{"scenario":"drift"}' >runtime/ci-drift.log 2>&1
grep 'Marking task as SUCCESS.*task_id=register_candidate' runtime/ci-drift.log
"$ML_DIR/waitress-serve" --listen=127.0.0.1:8000 --threads=8 --call api.app:create_app >runtime/ci-api.log 2>&1 &
API=$!
wait_http http://127.0.0.1:8000/health
"$ML_PYTHON" -m scripts.run_ab --workers 8
"$ML_PYTHON" -c 'import json; x=json.load(open("reports/metrics/decision.json")); assert x["decision"] in {"KEEP","INCONCLUSIVE","PROMOTE"}'
