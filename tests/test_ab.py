import os
import sqlite3

import numpy as np
import pandas as pd
import pytest

from api.app import assigned_arm, bucket, create_app
from src.common import FEATURES
from src.evaluation import decide, economic_outcomes, group_metrics, inference_statistics


class Predictor:
    classes_ = [1, 0]

    def predict_proba(self, frame):
        assert list(frame) == FEATURES
        q = float(frame.iloc[0, 0] > 10000)
        return [[q, 1-q]]


@pytest.fixture
def app_data(tmp_path):
    p = tmp_path/"events.sqlite"
    def loader(alias):
        if alias == "challenger" and not os.getenv("HAS_B"):
            raise LookupError("not loaded")
        return {"champion":"8", "challenger":"9"}[alias], Predictor()
    app = create_app(loader, p, "token", "local-test-salt")
    return app.test_client(), p


def test_assignment_is_stable_and_balanced():
    for value in (0, 10, 30, 50, 90, 100):
        users = [f"user-{i}" for i in range(6000)]
        a = [assigned_arm(x,value,"demo") for x in users]
        assert a == [assigned_arm(x,value,"demo") for x in users]
        assert abs(a.count("B")/len(a) - value/100) < .02
    assert bucket("1", "demo") != bucket("1", "experiment")
    for x in range(1,100):
        if assigned_arm(x,10) == "B":
            assert assigned_arm(x,30) == "B"


def test_api_changes_traffic_and_logs_prediction_feedback(app_data, monkeypatch):
    client, db_path = app_data
    auth = dict(Authorization="Bearer token")
    payload = dict(user_id="do-not-store", features={x: 15000 for x in FEATURES}, study="check")
    assert client.get("/health").status_code == 200
    assert client.post("/traffic",json={"b_pct":100}).status_code == 403
    assert client.post("/traffic",json={"b_pct":True},headers=auth).status_code == 400
    assert client.post("/traffic",json={"b_pct":100},headers=auth).status_code == 409
    monkeypatch.setenv("HAS_B","yes")
    switched = client.post("/traffic",json={"b_pct":100},headers=auth)
    assert switched.json == dict(A=0,B=100)
    prediction = client.post("/predict",json=payload)
    assert prediction.status_code == 200
    assert prediction.json["arm"] == "B"
    assert prediction.json["prediction"] == 1
    assert prediction.json["model_version"] == "9"
    request_id = prediction.json["request_id"]
    assert client.post("/feedback",json={"request_id":request_id,"target":1}).status_code == 403
    assert client.post("/feedback",json={"request_id":request_id,"target":1},headers=auth).status_code == 200
    assert client.post("/feedback",json={"request_id":request_id,"target":1},headers=auth).status_code == 200
    assert client.post("/feedback",json={"request_id":request_id,"target":0},headers=auth).status_code == 409
    assert client.get("/events.csv?study=check").status_code == 403
    exported = client.get("/events.csv?study=check",headers=auth).text
    assert request_id in exported and "do-not-store" not in exported
    assert client.get("/metrics?study=check").json["arms"][0]["labels"] == 1
    with sqlite3.connect(db_path) as db:
        event = db.execute("SELECT target,user_hash FROM events WHERE request_id=?",[request_id]).fetchone()
        assert event[0] == 1 and len(event[1]) == 64


def test_invalid_and_unavailable_logged(app_data,monkeypatch):
    client, db_path = app_data
    auth = dict(Authorization="Bearer token")
    invalid = {"user_id": 1, "features": {"target": 1}, "study": "check"}
    assert client.post("/predict",json=invalid).status_code == 400
    monkeypatch.setenv("HAS_B","yes")
    assert client.post("/traffic",json={"b_pct":100},headers=auth).status_code == 200
    monkeypatch.delenv("HAS_B")
    valid = {"user_id": 1, "features": dict.fromkeys(FEATURES, 0), "study": "check"}
    run = client.post("/predict",json=valid)
    assert run.status_code == 503
    assert client.get("/health").status_code == 503
    with sqlite3.connect(db_path) as db:
        assert db.execute("SELECT http_status FROM events ORDER BY created_at").fetchall() == [(400,), (503,)]


def artificial(counts):
    y = [0]*sum(counts[:2])+[1]*sum(counts[2:])
    h = [0]*counts[0]+[1]*counts[1]+[0]*counts[2]+[1]*counts[3]
    return pd.DataFrame(dict(target=y,prediction=h,probability=np.array(h)*.8+.1,http_status=200,latency_ms=5))


def test_metrics_business():
    x = artificial([2,1,1,2])
    a = group_metrics(x)
    assert [a["accuracy"], a["f1"], a["roc_auc"]] == pytest.approx([2/3]*3)
    assert a["approval_rate"] == .5
    assert a["approved_default_rate"] == pytest.approx(1/3)
    assert a["revenue_proxy"] == -50
    assert a["ecl_proxy"] == pytest.approx(500/6)
    assert economic_outcomes([0,0,1,1],[0,1,0,1]).tolist() == [100,0,-500,0]


@pytest.mark.parametrize("a,b,decision", [
    ([1600,350,400,250], [1750,200,200,450], "PROMOTE"),
    ([1750,200,200,450], [1600,350,400,250], "KEEP"),
    ([1750,200,200,450], [1750,200,200,450], "INCONCLUSIVE"),
    ([16,3,4,2], [17,2,2,4], "INCONCLUSIVE"),
])
def test_decision_cases(a,b,decision):
    frames = {g: artificial(x) for g,x in zip("AB",[a,b])}
    groups = {g: group_metrics(x) for g,x in frames.items()}
    stats = inference_statistics(frames,groups,50)
    result = decide(groups,stats,dict(A="1",B="2"),"unit",50)
    assert result["decision"] == decision
    assert decide(groups,stats,dict(A="2",B="2"),"unit",50)["decision"] == "INCONCLUSIVE"
