"""Registry aliases, auditable promotion and rollback for the local demo stack."""
import argparse
from datetime import datetime, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
from uuid import uuid4

import mlflow
import mlflow.sklearn
import requests
from mlflow.tracking import MlflowClient

from src.common import OUTPUT

MODEL_NAME = os.getenv("MLFLOW_MODEL_NAME", "credit-risk")
CHAMPION, CHALLENGER, ROLLBACK = "champion", "challenger", "rollback"


def client():
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(uri)
    return MlflowClient(tracking_uri=uri)


def resolve_alias(alias):
    return str(client().get_model_version_by_alias(MODEL_NAME, alias).version)


@lru_cache(maxsize=4)
def _load_version(uri, name, version):
    mlflow.set_tracking_uri(uri)
    return mlflow.sklearn.load_model(f"models:/{name}/{version}")


def load_version(version):
    c = client()
    return _load_version(c.tracking_uri, MODEL_NAME, str(version))


def load_alias(alias):
    version = resolve_alias(alias)
    return version, load_version(version)


def archive_decision(action, before, after, details):
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "from": before,
        "to": after,
        "details": details,
    }
    directory = OUTPUT / "registry_history"
    directory.mkdir(parents=True, exist_ok=True)
    file = directory / f"{action.lower()}-{uuid4().hex}.json"
    file.write_text(json.dumps(event, indent=2, ensure_ascii=False))
    return event


def initialize(version, model_name=None, registry_client=None):
    """First registration only. Re-running baseline must not reset Production."""
    name = model_name or MODEL_NAME
    c = registry_client or client()
    try:
        return str(c.get_model_version_by_alias(name, CHAMPION).version)
    except mlflow.exceptions.MlflowException as e:
        if e.error_code not in {"RESOURCE_DOES_NOT_EXIST", "INVALID_PARAMETER_VALUE"}:
            raise
    c.set_registered_model_alias(name, CHAMPION, str(version))
    c.set_model_version_tag(name, str(version), "lifecycle", "production")
    return str(version)


def stage(version, accepted, model_name=None, registry_client=None):
    name = model_name or MODEL_NAME
    c = registry_client or client()
    c.set_model_version_tag(name, version, "quality_gate", "pass" if accepted else "fail")
    c.set_model_version_tag(name, version, "lifecycle", "staging" if accepted else "quality_rejected")
    if accepted:
        c.set_registered_model_alias(name, CHALLENGER, version)


def promote(evidence, model_name=None, registry_client=None):
    """Effectful only for a PROMOTE result bound to the current pair."""
    name = model_name or MODEL_NAME
    c = registry_client or client()
    if evidence.get("decision") != "PROMOTE":
        raise ValueError("A/B report did not authorize promotion")
    before = str(c.get_model_version_by_alias(name, CHAMPION).version)
    after = str(c.get_model_version_by_alias(name, CHALLENGER).version)
    versions = evidence.get("versions", {})
    if before == after or (str(versions.get("A")), str(versions.get("B"))) != (before, after):
        raise ValueError("A/B evidence does not match the current registry aliases")
    version = c.get_model_version(name, after)
    if version.tags.get("quality_gate") != "pass":
        raise ValueError("Challenger did not pass the offline quality gate")
    c.set_registered_model_alias(name, ROLLBACK, before)
    c.set_registered_model_alias(name, CHAMPION, after)
    c.delete_registered_model_alias(name, CHALLENGER)
    c.set_model_version_tag(name, before, "lifecycle", "previous_production")
    c.set_model_version_tag(name, after, "lifecycle", "production")
    return archive_decision("PROMOTE", before, after, evidence)


def rollback(reason, model_name=None, registry_client=None):
    name = model_name or MODEL_NAME
    c = registry_client or client()
    before = str(c.get_model_version_by_alias(name, CHAMPION).version)
    after = str(c.get_model_version_by_alias(name, ROLLBACK).version)
    if before == after:
        raise ValueError("Rollback target already active")
    c.set_registered_model_alias(name, CHAMPION, after)
    c.set_registered_model_alias(name, ROLLBACK, before)
    c.set_model_version_tag(name, before, "lifecycle", "rolled_back")
    c.set_model_version_tag(name, after, "lifecycle", "production")
    return archive_decision("ROLLBACK", before, after, {"reason": reason})


def require_experiment_paused(api_url):
    response = requests.get(f"{api_url.rstrip('/')}/traffic", timeout=5)
    response.raise_for_status()
    if response.json() != {"A": 100, "B": 0}:
        raise ValueError("Set live Flask traffic to A=100%, B=0% before switching aliases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=os.getenv("AB_API_URL", "http://127.0.0.1:8000"))
    commands = parser.add_subparsers(dest="action", required=True)
    p = commands.add_parser("promote")
    p.add_argument("decision_json", type=Path)
    p = commands.add_parser("rollback")
    p.add_argument("--reason", required=True)
    args = parser.parse_args()
    require_experiment_paused(args.api_url)
    event = (
        promote(json.loads(args.decision_json.read_text()))
        if args.action == "promote" else rollback(args.reason)
    )
    print(json.dumps(event, ensure_ascii=False))


if __name__ == "__main__":
    main()
