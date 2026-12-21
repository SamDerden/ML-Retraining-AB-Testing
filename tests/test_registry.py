"""Registry promotion/rollback with a real, isolated SQLite MLflow store."""
import json

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src import registry
from src.training import score


def test_metrics_binary_default():
    report = score([0, 0, 1, 1], [.2, .7, .8, .99])
    assert report["confusion_matrix"] == [[1, 1], [0, 2]]
    assert report["precision"] == pytest.approx(2 / 3)
    assert report["recall"] == 1
    assert report["f1"] == pytest.approx(.8)
    assert report["roc_auc"] == 1


def test_tracking_registry_full_lifecycle(tmp_path, monkeypatch):
    uri = f"sqlite:///{tmp_path / 'registry.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(registry, "OUTPUT", tmp_path)
    name = registry.MODEL_NAME
    c = MlflowClient(tracking_uri=uri)
    mlflow.set_tracking_uri(uri)
    c.create_experiment("registry-isolated-test", artifact_location=(tmp_path / "artifacts").as_uri())
    mlflow.set_experiment("registry-isolated-test")
    x = pd.DataFrame({"value": [1., 2., 3., 4.]})
    model = LogisticRegression().fit(x, [0, 0, 1, 1])
    versions = []
    for role in ["test-A", "test-B"]:
        with mlflow.start_run(run_name=role):
            mlflow.log_param("role", role)
            mlflow.log_metric("test_metric", 1.0)
            info = mlflow.sklearn.log_model(model, "model", pip_requirements=[])
            v = mlflow.register_model(info.model_uri, name)
            versions.append(str(v.version))
    a, b = versions
    assert registry.initialize(a) == a
    assert registry.initialize(b) == a
    registry.stage(b, False)
    assert c.get_model_version(name, b).tags["quality_gate"] == "fail"
    registry.stage(b, True)
    assert registry.resolve_alias("challenger") == b
    ver, loaded = registry.load_alias("champion")
    assert ver == a
    assert loaded.predict_proba(x).tolist() == model.predict_proba(x).tolist()
    with pytest.raises(ValueError, match="did not authorize"):
        registry.promote({"decision": "INCONCLUSIVE", "versions": {"A": a, "B": b}})
    with pytest.raises(ValueError, match="does not match"):
        registry.promote({"decision": "PROMOTE", "versions": {"A": b, "B": a}})
    assert registry.resolve_alias("champion") == a
    # Controlled evidence exercises deployment, not a measured business outcome.
    event = registry.promote({"decision": "PROMOTE", "versions": {"A": a, "B": b},
                              "study": "controlled_registry_test"})
    assert event["to"] == b and registry.resolve_alias("champion") == b
    assert registry.resolve_alias("rollback") == a
    event = registry.rollback("test restore")
    assert event["to"] == a and registry.resolve_alias("champion") == a
    history = [json.loads(p.read_text()) for p in (tmp_path / "registry_history").glob("*.json")]
    assert {event["action"] for event in history} == {"PROMOTE", "ROLLBACK"}
    assert c.get_run(c.get_model_version(name, b).run_id).data.metrics["test_metric"] == 1.0
