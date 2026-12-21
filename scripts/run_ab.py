"""One fixed-split offline A/B replay via HTTP; aggregate outputs can be shared."""
import argparse
import concurrent.futures
import io
from hashlib import sha256
import json
import os
from pathlib import Path
import threading

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from scipy import stats
from sklearn import metrics as sk

from src.common import DATA, FEATURES, OUTPUT
from src.evaluation import comparison, decide, group_metrics, inference_statistics

ARM_COLORS = {"A": "#3465C8", "B": "#0B9E91"}


class Replay:
    def __init__(self, base_url, token):
        self.base_url = base_url.rstrip("/")
        self.auth = {"Authorization": f"Bearer {token}"}
        self.local = threading.local()

    def send(self, method, path, *, admin=False, **kwargs):
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        return self.local.session.request(method, self.base_url + path, headers=self.auth if admin else {},
                                          timeout=(3, 60), **kwargs)

    def json(self, method, path, *, admin=False, **kwargs):
        r = self.send(method, path, admin=admin, **kwargs)
        r.raise_for_status()
        return r.json()

    def predict(self, user_id, features, study, label=None):
        r = self.send("POST", "/predict", json=dict(user_id=user_id, features=features, study=study))
        out = r.json()
        out["http_status"] = r.status_code
        if label is not None and r.ok:
            self.json("POST", "/feedback", admin=True, json={"request_id": out["request_id"], "target": label})
        return out

    def cfg(self, pct):
        actual = self.json("POST", "/traffic", admin=True, json={"b_pct": pct})
        if actual != {"A": 100-pct, "B": pct}:
            raise RuntimeError(f"traffic mismatch: {actual}")

    def versions(self):
        models = self.json("GET", "/models")
        if not all(models[g]["ready"] for g in "AB"):
            raise RuntimeError("Both models must be loaded")
        return {g: models[g]["version"] for g in "AB"}


def export_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def audit_routing(client, pool, study, count):
    # Synthetic feature vectors and separate study namespace; no held-out labels.
    features = {key: 0 for key in FEATURES}
    findings = []
    audit_id = study + "-audit"
    users = [f"probe-{i}" for i in range(count)]
    for pct in (50, 30, 10):
        client.cfg(pct)
        responses = list(pool.map(lambda u: client.predict(u, features, audit_id), users))
        counts = [sum(x["arm"] == g for x in responses) for g in "AB"]
        if sum(counts) != count or any(x["http_status"] != 200 for x in responses):
            raise RuntimeError("Routing audit did not return valid HTTP/model responses")
        again = client.predict(users[3], features, audit_id)
        consistent = again["arm"] == responses[3]["arm"]
        p = stats.chisquare(counts, [count * (100-pct)/100, count * pct/100]).pvalue
        findings.append(dict(b_pct=pct, counts=dict(zip("AB", counts)), sample_ratio_p=float(p), sticky=consistent))
        if not consistent:
            raise RuntimeError("Same study and stable configuration did not preserve assignment")
    return findings


def figures(groups, rows, b_pct, directory):
    directory.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 11})

    def save(fig, name):
        fig.tight_layout(pad=1.5)
        fig.savefig(directory / f"{name}.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    keys = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]
    x = np.arange(len(keys))
    for j,g in enumerate("AB"):
        ys = [groups[g][k.lower().replace("-","_")] for k in keys]
        bars = ax.bar(x + (j-.5)*.37, [float("nan") if y is None else y for y in ys], width=.37, color=ARM_COLORS[g], label=g)
        ax.bar_label(bars, labels=[f"{y:.3f}" if y is not None else "н/д" for y in ys], fontsize=9, padding=3)
    ax.set_xticks(x, keys)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Метрика")
    ax.legend(loc="upper center", ncols=2, frameon=False)
    save(fig, "ab_quality")

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot([0,1],[0,1], color="#ACADB7", linestyle="--")
    for g in "AB":
        ok = rows[g][rows[g].target.notna()]
        if ok.target.nunique() == 2:
            fpr, tpr, _ = sk.roc_curve(ok.target, ok.probability)
            ax.plot(fpr,tpr,color=ARM_COLORS[g], label=f"{g} · AUC {groups[g]['roc_auc']:.3f}")
    ax.set(xlabel="Доля ложных срабатываний", ylabel="Доля найденных дефолтов", xlim=(0,1),ylim=(0,1))
    if ax.get_legend_handles_labels()[1]:
        ax.legend(loc="lower right", frameon=False)
    save(fig, "ab_roc")

    fig, axes = plt.subplots(1,2,figsize=(8,3.8))
    global_max = max(groups[g]["confusion_matrix"][i][j] for g in "AB" for i in range(2) for j in range(2))
    for g,ax in zip("AB", axes):
        cm = np.asarray(groups[g]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=max(1,global_max))
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,str(v),ha="center",va="center",color="white" if v>global_max*.55 else "#203554",fontsize=16)
        ax.set_xticks([0,1],["Нет дефолта","Дефолт"]); ax.set_yticks([0,1],["Нет дефолта","Дефолт"])
        ax.set(xlabel="Предсказано",ylabel="Факт",title=f"Модель {g}")
    save(fig, "ab_confusion")

    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    total = sum(groups[g]["requests"] for g in "AB")
    vals = [groups[g]["requests"]/total*100 if total else 0 for g in "AB"]
    bars = ax.bar(list("AB"), vals, color=list(ARM_COLORS.values()), width=.5)
    ax.bar_label(bars, labels=[f"{p:.2f}% · n={groups[g]['requests']}" for g,p in zip("AB",vals)], padding=3)
    ax.plot([-.25,.25],[100-b_pct]*2,color="#F59E0B"); ax.plot([.75,1.25],[b_pct]*2,color="#F59E0B",label="План")
    ax.set(ylabel="Доля трафика",ylim=(0,100))
    ax.legend(frameon=False)
    save(fig,"ab_traffic")

    fig, ax = plt.subplots(figsize=(7, 3.5))
    for g in "AB":
        valid = rows[g].loc[rows[g].http_status.eq(200), "latency_ms"].to_numpy()
        if len(valid):
            valid = np.sort(valid)
            ax.plot(valid, np.arange(1,len(valid)+1)/len(valid), label=g, color=ARM_COLORS[g])
    ax.axhline(.95,ls="--",color="#8B96A7")
    ax.set(xscale="log", xlabel="Задержка сервера, мс · логарифмическая шкала", ylabel="Доля ответов не медленнее")
    if ax.get_legend_handles_labels()[1]:
        ax.legend(frameon=False)
    save(fig, "ab_latency")


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", default=os.getenv("AB_URL", "http://127.0.0.1:8000"))
    cli.add_argument("--study", default="credit-v1")
    cli.add_argument("--b-pct", type=int, default=50)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--routing-probes", type=int, default=300)
    cli.add_argument("--data", type=Path, default=Path(DATA)/"ab.csv")
    cli.add_argument("--out", type=Path, default=Path(OUTPUT))
    cli.add_argument("--figures", type=Path, default=Path("reports/figures"))
    cli.add_argument("--audit-only", action="store_true", help="Only run synthetic traffic checks; never open Test")
    args = cli.parse_args(argv)
    if not 0 < args.b_pct < 100 or args.workers < 1:
        cli.error("A/B requires nonzero traffic in both arms and at least one worker")
    token = os.environ.get("AB_ADMIN_TOKEN")
    if not token:
        cli.error("AB_ADMIN_TOKEN is required")
    c = Replay(args.url, token)
    args.out.mkdir(parents=True, exist_ok=True)
    old_pct = c.json("GET", "/traffic")["B"]
    versions = c.versions()
    if not args.audit_only:
        # Validate fit-independent data constraints before spending replay capacity.
        split_bytes = args.data.read_bytes()
        split_sha256 = sha256(split_bytes).hexdigest()
        table = pd.read_csv(io.BytesIO(split_bytes))
        if table.id.isna().any() or table.id.duplicated().any() or not table.target.isin([0,1]).all() or len(table) == 0:
            raise RuntimeError("Held-out partition needs unique non-null IDs and binary non-null targets")
        if not set(FEATURES).issubset(table):
            raise RuntimeError("Held-out partition lacks model features")
        if c.json("GET", "/metrics", params={"study":args.study})["arms"]:
            raise RuntimeError("Study already contains requests; don't duplicate the same held-out observations")
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        try:
            if args.routing_probes:
                routing = audit_routing(c, pool, args.study, args.routing_probes)
                export_json(args.out/"routing_audit.json", routing)
            if args.audit_only:
                return
            c.cfg(args.b_pct)
            dataset = table[["id", *FEATURES, "target"]].sample(frac=1, random_state=42)
            def send_row(row):
                user, *raw, target = row
                features = {k: (None if pd.isna(v) else v) for k,v in zip(FEATURES,raw)}
                return c.predict(str(user), features, args.study, int(target))
            results = list(pool.map(send_row, dataset.itertuples(index=False, name=None)))
            for result in results:
                arm=result["arm"]
                if arm not in versions:
                    raise RuntimeError("Unassigned held-out request")
                if result["model_version"] is not None and result["model_version"] != versions[arm]:
                    raise RuntimeError("Model version changed during replay")
            current = c.json("GET", "/traffic")
            if c.versions() != versions or current["B"] != args.b_pct:
                raise RuntimeError("Live model aliases or traffic config changed during replay")
            raw = c.send("GET", "/events.csv", params={"study":args.study}, admin=True)
            raw.raise_for_status()
            logs = pd.read_csv(io.StringIO(raw.text), dtype={"request_id":str, "model_version":str, "user_hash":str})
            if len(logs) != len(dataset) or logs.user_hash.duplicated().any() or not logs.b_pct.eq(args.b_pct).all():
                raise RuntimeError("Stored requests do not match one fixed-config, unique-user experiment")
            if set(logs.request_id) != {x["request_id"] for x in results}:
                raise RuntimeError("Stored IDs differ from responses")
            if (logs.http_status.eq(200) & logs.target.isna()).any():
                raise RuntimeError("Successful responses have incomplete feedback")
            for g in "AB":
                if not logs[logs.arm.eq(g) & logs.http_status.eq(200)].model_version.eq(versions[g]).all():
                    raise RuntimeError("Stored records have a different registered version")
            frames = {g: logs[logs.arm.eq(g)] for g in "AB"}
            groups = {g: group_metrics(frames[g]) for g in "AB"}
            tests = inference_statistics(frames, groups, args.b_pct)
            decision = decide(groups, tests, versions, args.study, args.b_pct)
            aggregates = dict(study=args.study, b_pct=args.b_pct, versions=versions, groups=groups,
                              test_sha256=split_sha256, client_workers=args.workers,
                              n_unique=len(logs), primary="binary F1 on class 1", decision=decision["decision"], statistical_tests=tests)
            pd.DataFrame(comparison(groups)).to_csv(args.out/"ab_comparison.csv", index=False)
            pd.DataFrame(tests).to_csv(args.out/"ab_tests.csv", index=False)
            figures(groups, frames, args.b_pct, args.figures)
            export_json(args.out/"ab_report.json", aggregates)
            decision["test_sha256"] = split_sha256
            export_json(args.out/"decision.json", decision)
            # Do not publish request-level feature rows. The raw SQLite and authenticated CSV remain local.
            print(json.dumps({"versions":versions, "n":len(logs), "decision":decision["decision"], "report":str(args.out/"ab_report.json")}, ensure_ascii=False))
        finally:
            c.cfg(old_pct)


if __name__ == "__main__":
    main()
