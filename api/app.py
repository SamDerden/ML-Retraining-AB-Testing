"""Flask service to replay a double-arm study without exposing raw customer IDs."""
import csv
import hashlib
import hmac
import io
import json
import math
import os
import sqlite3
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd
from flask import Flask, Response, jsonify, request
from werkzeug.exceptions import BadRequest, RequestEntityTooLarge

import src.common as common

SCHEMA = """
CREATE TABLE IF NOT EXISTS config(id INTEGER PRIMARY KEY CHECK(id=1), b_pct INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS events (
  request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, study TEXT,
  user_hash TEXT, arm TEXT, model_alias TEXT, model_version TEXT, b_pct INTEGER,
  features TEXT, prediction INTEGER, probability REAL, latency_ms REAL NOT NULL,
  http_status INTEGER NOT NULL, target INTEGER, feedback_at TEXT
);
CREATE INDEX IF NOT EXISTS events_study ON events(study,arm);
"""


def bucket(user_id, study="default"):
    salted = json.dumps([study, str(user_id)], ensure_ascii=False, separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(salted.encode()).digest()[:8], "big") / 2**64


def assigned_arm(user_id, b_pct, study="default"):
    return "B" if bucket(user_id, study) < b_pct / 100 else "A"


def validate_features(item):
    if not isinstance(item, dict) or set(item) != set(common.FEATURES):
        raise ValueError(f"features must contain exactly: {', '.join(common.FEATURES)}")
    categorical = set(getattr(common, "CATEGORICAL", getattr(common, "CAT_FEATURES", [])))
    features = {}
    for key in common.FEATURES:
        value = item[key]
        if value is None:
            features[key] = None
        elif key in categorical:
            if type(value) not in (str, int, float) or (isinstance(value, float) and not math.isfinite(value)):
                raise ValueError(f"invalid categorical value for {key}")
            features[key] = str(value)
            if len(features[key]) > 100:
                raise ValueError(f"categorical value too long for {key}")
        else:
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number or null")
            features[key] = value
    return features


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def probability_pos(model, frame):
    probs = model.predict_proba(frame)
    classes = list(getattr(model, "classes_", (0, 1)))
    if 1 in classes:
        positive = classes.index(1)
    else:
        positive = [str(x) for x in classes].index("1")
    p = float(probs[0][positive])
    if not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("invalid probability returned by registered model")
    return p


def create_app(registry_loader=None, db_path=None, admin_token=None, log_secret=None):
    if registry_loader is None:
        from src.registry import load_alias
        registry_loader = load_alias
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 32 * 1024
    db_path = Path(db_path or os.getenv("AB_DB_PATH", "runtime/ab.sqlite"))
    admin_token = admin_token or os.getenv("AB_ADMIN_TOKEN")
    secret = log_secret or os.getenv("AB_LOG_SECRET")
    if not admin_token or not secret:
        raise RuntimeError("AB_ADMIN_TOKEN and AB_LOG_SECRET must be set")
    db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def connect():
        db = sqlite3.connect(db_path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    with connect() as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(SCHEMA)
        db.execute("INSERT OR IGNORE INTO config VALUES(1,0)")

    def get_pct(db):
        return db.execute("SELECT b_pct FROM config WHERE id=1").fetchone()[0]

    def authorized():
        supplied = request.headers.get("Authorization", "").encode()
        return hmac.compare_digest(supplied, f"Bearer {admin_token}".encode())

    def models():
        resolved = {}
        for arm, alias in [("A", "champion"), ("B", "challenger")]:
            try:
                version, _ = registry_loader(alias)
                resolved[arm] = {"alias": alias, "version": str(version), "ready": True}
            except Exception:
                resolved[arm] = {"alias": alias, "version": None, "ready": False}
        return resolved

    @app.get("/health")
    def health():
        resolved = models()
        with connect() as db:
            configured = get_pct(db)
        ready = resolved["A"]["ready"] and (configured == 0 or resolved["B"]["ready"])
        return jsonify(status="ok" if ready else "unavailable", models=resolved), 200 if ready else 503

    @app.get("/models")
    def list_models():
        return jsonify(models())

    @app.get("/traffic")
    def traffic():
        with connect() as db:
            b = get_pct(db)
        return jsonify(A=100-b, B=b)

    @app.post("/traffic")
    def change_traffic():
        if not authorized():
            return jsonify(error="administrator authorization required"), 403
        body = request.get_json(silent=True)
        b = body.get("b_pct") if isinstance(body, dict) else None
        if type(b) is not int or not 0 <= b <= 100:
            return jsonify(error="b_pct must be an integer in [0,100]"), 400
        if b and not models()["B"]["ready"]:
            return jsonify(error="challenger unavailable"), 409
        with connect() as db:
            db.execute("UPDATE config SET b_pct=? WHERE id=1", (b,))
        return jsonify(A=100-b, B=b)

    @app.post("/predict")
    def predict():
        start = time.perf_counter()
        request_id = str(uuid4())
        study = user_hash = arm = alias = version = encoded = yhat = p = b = None
        response = {}
        status = 400
        try:
            body = request.get_json(silent=True)
            if not isinstance(body, dict) or set(body) - {"user_id", "features", "study"}:
                raise ValueError("expected JSON with user_id, features and optional study")
            user, study = body.get("user_id"), body.get("study", "default")
            if type(user) not in (str, int) or not str(user).strip() or len(str(user)) > 150:
                raise ValueError("user_id must be a nonempty string or integer")
            if not isinstance(study, str) or not study or len(study) > 100 or not all(c.isascii() and (c.isalnum() or c in "-_") for c in study):
                study = None
                raise ValueError("invalid study ID")
            user_hash = hmac.new(secret.encode(), str(user).encode(), hashlib.sha256).hexdigest()
            with connect() as db:
                b = get_pct(db)
            arm = assigned_arm(user, b, study)
            alias = "champion" if arm == "A" else "challenger"
            features = validate_features(body.get("features"))
            encoded = json.dumps(features, ensure_ascii=False, allow_nan=False)
            try:
                version, model = registry_loader(alias)
                version = str(version)
                p = probability_pos(model, pd.DataFrame([features], columns=common.FEATURES))
                yhat = int(p >= 0.5)
            except Exception:
                app.logger.exception("registry/inference failure for request %s", request_id)
                response = {"error": "assigned model unavailable"}
                status = 503
            else:
                status = 200
                response = {"prediction": yhat, "probability": p}
        except RequestEntityTooLarge:
            response = {"error": "request body too large"}
            status = 413
        except (ValueError, TypeError, BadRequest) as exc:
            response = {"error": str(exc)}
        if not isinstance(study, str) or len(study) > 100:
            study = None
        ms = (time.perf_counter() - start) * 1000
        with connect() as db:
            db.execute(
                """INSERT INTO events(request_id,created_at,study,user_hash,arm,model_alias,
                   model_version,b_pct,features,prediction,probability,latency_ms,http_status)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (request_id, utcnow(), study, user_hash, arm, alias, version, b, encoded, yhat, p, ms, status),
            )
        return jsonify(request_id=request_id, arm=arm, model_version=version, latency_ms=ms, **response), status

    @app.post("/feedback")
    def feedback():
        if not authorized():
            return jsonify(error="feedback writer authorization required"), 403
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("request_id"), str) or type(body.get("target")) is not int or body["target"] not in (0, 1):
            return jsonify(error="request_id and binary integer target required"), 400
        with connect() as db:
            # Serialize conflicting label writes: a prior SELECT alone does not
            # start a write transaction in sqlite3's default transaction mode.
            db.execute("BEGIN IMMEDIATE")
            event = db.execute("SELECT http_status,target FROM events WHERE request_id=?", (body["request_id"],)).fetchone()
            if event is None:
                return jsonify(error="prediction not found"), 404
            if event["http_status"] != 200 or event["target"] not in (None, body["target"]):
                return jsonify(error="unsuccessful prediction or conflicting label"), 409
            db.execute("UPDATE events SET target=?,feedback_at=COALESCE(feedback_at,?) WHERE request_id=?", (body["target"], utcnow(), body["request_id"]))
        return jsonify(status="recorded")

    @app.get("/metrics")
    def metrics():
        study = request.args.get("study", "default")
        with connect() as db:
            rows = db.execute("""SELECT COALESCE(arm,'unassigned') arm, COUNT(*) n,
                    SUM(http_status >= 400) errors, COUNT(target) labels,
                    AVG(latency_ms) mean_latency_ms FROM events WHERE study=? GROUP BY arm""", (study,)).fetchall()
        return jsonify(study=study, arms=[dict(row) for row in rows])

    @app.get("/events.csv")
    def export():
        if not authorized():
            return jsonify(error="administrator authorization required"), 403
        study = request.args.get("study", "default")
        with connect() as db:
            cursor = db.execute("SELECT * FROM events WHERE study=? ORDER BY created_at", (study,))
            buf = io.StringIO()
            writer = csv.writer(buf)
            writer.writerow([col[0] for col in cursor.description])
            writer.writerows(cursor)
        return Response(buf.getvalue(), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=events.csv"})

    return app


if __name__ == "__main__":
    create_app().run(host=os.getenv("AB_HOST", "127.0.0.1"), port=int(os.getenv("AB_PORT", "8000")), debug=False)
