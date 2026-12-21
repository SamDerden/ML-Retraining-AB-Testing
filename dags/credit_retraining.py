"""Airflow orchestration, with ML isolated in a separate Python environment."""
from datetime import timedelta
import json
import os
from pathlib import Path
import subprocess
import sys
import pendulum
from airflow import DAG
from airflow.operators.python import PythonOperator, BranchPythonOperator
from airflow.operators.empty import EmptyOperator
from airflow.utils.trigger_rule import TriggerRule

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))

def call(*args, capture=False, **env):
    p = subprocess.run([os.environ.get("ML_PYTHON", sys.executable), "-m", *args],
        cwd=ROOT, check=True, timeout=3600, text=True, capture_output=capture,
        env={**os.environ, **env})
    return p.stdout if capture else None

def measure(**context):
    conf = context["dag_run"].conf or {}
    day = context["logical_date"].strftime("%Y%m%d")
    scenario = conf.get("scenario", os.getenv("SCHEDULED_SCENARIO","current"))
    if scenario not in {"control", "drift", "current"}:
        raise ValueError("Недопустимый сценарий")
    # Scheduled uses the external current.csv; service does not silently replace it with a demo.
    result = json.loads(call("src.monitoring", scenario, capture=True))
    print(json.dumps({"day":day,**result},indent=2))
    return {"scenario":scenario,"trigger":result["trigger"]}

def choose(ti):
    return "retrain_candidate" if ti.xcom_pull(task_ids="measure_psi")["trigger"] else "skip_retraining"

def retrain(**context):
    # This stage applies validation quality gating; it never changes the champion alias.
    call("src.training", "automl", TRAINING_RUN_ID=context["run_id"])

def register_candidate():
    call("src.training", "register-candidate")

with DAG("credit_retraining_ab", description="Ежедневный PSI, ветвление и AutoML",
         schedule="@daily", start_date=pendulum.datetime(2025,1,1,tz="UTC"),
         catchup=False, max_active_runs=1,
         default_args={"retries":1,"retry_delay":timedelta(minutes=1)},
         tags=["credit","drift","mlflow"]) as dag:
    m=PythonOperator(task_id="measure_psi",python_callable=measure)
    b=BranchPythonOperator(task_id="threshold_branch",python_callable=choose)
    skip=EmptyOperator(task_id="skip_retraining")
    train=PythonOperator(task_id="retrain_candidate",python_callable=retrain,
                         execution_timeout=timedelta(hours=1))
    reg=PythonOperator(task_id="register_candidate",python_callable=register_candidate)
    end=EmptyOperator(task_id="finish",trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    m >> b >> [train,skip]
    train >> reg >> end
    skip >> end
