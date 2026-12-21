"""Fit baseline or AutoML challenger without reading the final A/B split."""
import argparse
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from hashlib import sha256
import importlib.metadata
import json
import logging
import traceback
import os
from pathlib import Path
from time import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "2")

from catboost import CatBoostClassifier
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.common import DATA, FEATURES, OUTPUT, SEED
from src.registry import MODEL_NAME, client, initialize, load_version, stage

LOG = logging.getLogger(__name__)
THRESHOLD = 0.5
CV_FOLDS = 3
CANDIDATES = ("lr", "dt", "rf", "et", "gbc", "ada", "catboost", "xgboost", "lightgbm")
MIN_F1 = float(os.getenv("MIN_CANDIDATE_F1", "0.35"))
MIN_AUC = float(os.getenv("MIN_CANDIDATE_AUC", "0.65"))
MODELS = Path(os.getenv("MODEL_DIR", str(DATA.parent / "models")))
PACKAGES = ["mlflow", "scikit-learn", "numpy", "pandas", "scipy", "joblib", "catboost"]
AUTOML_PACKAGES = ["pycaret", "xgboost", "lightgbm", "imbalanced-learn", "category-encoders"]


def load_split(name):
    path = DATA / f"{name}.csv"
    df = pd.read_csv(path)
    if not set([*FEATURES, "target", "id"]).issubset(df.columns):
        raise ValueError(f"{path}: missing required columns")
    if df.id.duplicated().any() or set(df.target.unique()) != {0, 1}:
        raise ValueError(f"{path}: expected unique IDs and both binary labels")
    return df, sha256(path.read_bytes()).hexdigest()


def predict(model, x):
    classes = list(model.classes_)
    if set(classes) != {0, 1}:
        raise ValueError(f"Unexpected classes {classes!r}")
    return model.predict_proba(x)[:, classes.index(1)]


def score(y, probability):
    predicted = (np.asarray(probability) >= THRESHOLD).astype(int)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
    }


def json_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def publish(model, train, val, hashes, role, meta, training_artifacts=()):
    registered_client = client()
    x = val[FEATURES]
    probability = predict(model, x)
    validation = score(val.target, probability)
    dependencies = PACKAGES + (AUTOML_PACKAGES if role == "candidate" else [])
    pip_requirements = [f"{name}=={importlib.metadata.version(name)}" for name in dependencies]
    mlflow.set_experiment(f"credit-risk-{role}" if role == "baseline" else "credit-risk-candidate-registration")
    with mlflow.start_run(run_name=role):
        run_id = mlflow.active_run().info.run_id
        for key, value in validation.items():
            if key != "confusion_matrix":
                mlflow.log_metric(f"validation_{key}", value)
        mlflow.log_params({
            "role": role, "seed": SEED, "threshold": THRESHOLD,
            "train_sha256": hashes[0], "validation_sha256": hashes[1],
            "train_n": len(train), "validation_n": len(val),
            "estimator": meta["estimator"],
        })
        mlflow.log_dict({"features": FEATURES, "positive_label": 1, "validation": validation,
                         "metadata": meta}, "credit-score-model.json")
        for path in training_artifacts:
            mlflow.log_artifact(str(path))
        info = mlflow.sklearn.log_model(
            model, artifact_path="model",
            signature=infer_signature(x.head(5), model.predict(x.head(5))),
            pip_requirements=pip_requirements,
        )
        registered = mlflow.register_model(info.model_uri, MODEL_NAME)
    version = str(registered.version)
    reloaded = load_version(version)
    max_probability_delta = float(np.max(np.abs(predict(reloaded, x.head(100)) - probability[:100])))
    if max_probability_delta > 1e-12:
        raise RuntimeError(f"Registry reload changed probabilities: {max_probability_delta}")
    registered_client.set_model_version_tag(MODEL_NAME, version, "serialization_verified", "true")
    registered_client.set_model_version_tag(MODEL_NAME, version, "role", role)
    registered_client.set_model_version_tag(MODEL_NAME, version, "validation_f1", str(validation["f1"]))
    registered_client.set_model_version_tag(MODEL_NAME, version, "validation_roc_auc", str(validation["roc_auc"]))
    registered_client.set_model_version_tag(MODEL_NAME, version, "train_sha256", hashes[0])
    registered_client.set_model_version_tag(MODEL_NAME, version, "validation_sha256", hashes[1])
    payload = {
        "run_id": run_id, "version": version, "model_name": MODEL_NAME,
        "train_n": len(train), "validation_n": len(val), "validation": validation,
        "train_sha256": hashes[0], "validation_sha256": hashes[1], "seed": SEED,
        "threshold": THRESHOLD, "registry_reload_max_probability_delta": max_probability_delta, **meta,
    }
    if role == "baseline":
        payload["champion_version"] = initialize(version)
    else:
        accepted = validation["f1"] >= MIN_F1 and validation["roc_auc"] >= MIN_AUC
        stage(version, accepted)
        payload["quality_gate"] = {
            "passed": accepted, "min_f1": MIN_F1, "min_roc_auc": MIN_AUC,
        }
    json_file(OUTPUT / f"{role}.json", payload)
    return payload


def fit_baseline(train, val, hashes):
    estimator = CatBoostClassifier(
        iterations=250, depth=5, learning_rate=0.05, random_seed=SEED,
        auto_class_weights="Balanced", thread_count=2, verbose=False, allow_writing_files=False,
    )
    model = Pipeline([("imputer", SimpleImputer(strategy="median")), ("catboost", estimator)])
    model.fit(train[FEATURES], train.target)
    return publish(model, train, val, hashes, "baseline",
                   {"estimator": "CatBoostClassifier", "hyperparameters": estimator.get_params()})


@contextmanager
def automl_logs():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    path = OUTPUT / "automl_technical.log"
    # Preserve complete technical traces and failed fits even on a failed task.
    with path.open("a", encoding="utf-8", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
        try:
            yield path
        except Exception:
            traceback.print_exc(file=log)
            while mlflow.active_run() is not None:
                mlflow.end_run(status="FAILED")
            raise


def complete_run_params(c, runs, configured):
    """Preserve configured estimator params when PyCaret auto-log cannot read them.

    With cross_validate(refit=False) CatBoost's unfitted fold template raises
    get_all_params(); get_params() on the same container configuration is valid.
    This fills configuration metadata, not metrics, and records the origin.
    """
    for run in runs:
        params = configured.get(run.info.run_name)
        if params and not run.data.params and "F1" in run.data.metrics:
            for name, value in params.items():
                c.log_param(run.info.run_id, name, value)
            c.set_tag(run.info.run_id, "params_source", "pycaret_estimator_container")
    return [c.get_run(run.info.run_id) for run in runs]


def fit_candidate(train, val, hashes):
    import joblib
    from pycaret.classification import ClassificationExperiment
    from pycaret.loggers import mlflow_logger

    # PyCaret 3.3.2's logger predates MLflow's thread-local run-stack wrapper.
    # In this single-thread training process, point only PyCaret's module at
    # the current thread's actual MLflow stack. The HTTP tracker/API is unchanged.
    stack = mlflow_logger._active_run_stack
    if not isinstance(stack, list) and callable(getattr(stack, "get", None)):
        resolved = stack.get()
        if not isinstance(resolved, list):
            raise RuntimeError("Unsupported MLflow active run stack")
        mlflow_logger._active_run_stack = resolved

    client()
    MODELS.mkdir(parents=True, exist_ok=True)
    experiment_name = "credit-risk-automl"
    fixed = [*FEATURES, "target"]
    # Project-defined validation is passed as test_data in PyCaret 3.x, but the
    # final independent A/B split is not read. All ranking uses train folds.
    started_ms = int(time() * 1000)
    with automl_logs() as log_path:
        exp = ClassificationExperiment()
        exp.setup(
            data=train[fixed], test_data=val[fixed],
            target="target", index=False, session_id=SEED, fold=CV_FOLDS,
            fold_strategy="stratifiedkfold", fold_shuffle=True,
            numeric_features=list(FEATURES), numeric_imputation="median",
            categorical_imputation="mode", n_jobs=1, use_gpu=False,
            log_experiment=True, experiment_name=experiment_name, log_data=False,
            system_log=str(OUTPUT / "automl_pycaret.log"), verbose=False,
            html=False, memory=False,
        )
        winner = exp.compare_models(include=list(CANDIDATES), sort="F1", errors="ignore", verbose=False)
        board = exp.pull().rename_axis("algorithm_id")
        if isinstance(winner, list) or board.empty:
            raise RuntimeError("PyCaret did not return a valid compared model")
        board.to_csv(OUTPUT / "automl_leaderboard.csv")
        model_path = MODELS / "candidate"
        exp.save_model(winner, str(model_path), verbose=False)
        saved = joblib.load(model_path.with_suffix(".pkl"))
        sample = val[FEATURES].head(100)
        predict(saved, sample)  # fail task if the packaged classifier cannot predict
        print("Saved PyCaret pipeline loaded and smoke-scored on validation.")
        while mlflow.active_run() is not None:
            mlflow.end_run(status="FINISHED")
    c = client()
    exp_info = c.get_experiment_by_name(experiment_name)
    runs = c.search_runs([exp_info.experiment_id], filter_string=f"attributes.start_time >= {started_ms}", max_results=1000)
    configured = {
        str(board.loc[alg_id, "Model"]): exp._all_models[alg_id].class_def(
            **exp._all_models[alg_id].args
        ).get_params()
        for alg_id in board.index
    }
    runs = complete_run_params(c, runs, configured)
    run_rows = [{
        "run_id": run.info.run_id, "status": run.info.status, "run_name": run.info.run_name,
        "start_time": run.info.start_time, "end_time": run.info.end_time,
        "params": run.data.params, "metrics": run.data.metrics,
        "params_source": run.data.tags.get("params_source", "pycaret_auto_log"),
    } for run in runs]
    runs_path = OUTPUT / "automl_runs.json"
    json_file(runs_path, run_rows)
    meta = {
        "estimator": type(winner).__name__, "hyperparameters": winner.get_params(),
        "cv_folds": CV_FOLDS, "ranking_metric": "F1",
        "workflow_run_id": os.getenv("TRAINING_RUN_ID"),
        "algorithms_requested": list(CANDIDATES),
        "algorithms_ranked": list(map(str, board.index)),
        "algorithms_not_ranked": sorted(set(CANDIDATES) - set(map(str, board.index))),
        "automl_experiment_id": exp_info.experiment_id, "automl_run_ids": [row["run_id"] for row in run_rows],
    }
    manifest = {
        "train_sha256": hashes[0], "validation_sha256": hashes[1],
        "model_sha256": sha256((MODELS / "candidate.pkl").read_bytes()).hexdigest(),
        "metadata": meta,
    }
    json_file(OUTPUT / "automl_manifest.json", manifest)
    return manifest


def register_candidate(train, val, hashes):
    import joblib

    manifest_path = OUTPUT / "automl_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    model_path = MODELS / "candidate.pkl"
    if (manifest["train_sha256"], manifest["validation_sha256"]) != hashes:
        raise ValueError("AutoML trained on a different partition revision")
    if manifest["model_sha256"] != sha256(model_path.read_bytes()).hexdigest():
        raise ValueError("Saved candidate pipeline does not match AutoML manifest")
    saved = joblib.load(model_path)
    return publish(saved, train, val, hashes, "candidate", manifest["metadata"],
                   [OUTPUT / name for name in (
                       "automl_leaderboard.csv", "automl_runs.json", "automl_technical.log",
                       "automl_pycaret.log", "automl_manifest.json",
                   )])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["baseline", "candidate", "automl", "register-candidate"])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    train, train_sha = load_split("baseline_train" if args.role == "baseline" else "retrain")
    val, val_sha = load_split("validation")
    if set(train.id) & set(val.id):
        raise ValueError("Training IDs intersect validation IDs")
    hashes = (train_sha, val_sha)
    if args.role == "baseline":
        result = fit_baseline(train, val, hashes)
    elif args.role in {"automl", "candidate"}:
        result = fit_candidate(train, val, hashes)
        if args.role == "candidate":
            result = register_candidate(train, val, hashes)
    else:
        result = register_candidate(train, val, hashes)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
