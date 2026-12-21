"""Каждый интервал определяется по эталону; крайние интервалы открыты."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from .common import DATA, OUTPUT, FEATURES, ROOT

def validate(data):
    if missing := set(FEATURES)-set(data):
        raise ValueError(f"Нет признаков: {sorted(missing)}")
    if len(data) < 200 or not np.isfinite(data[FEATURES].to_numpy(dtype=float)).all():
        raise ValueError("Некорректный текущий пакет (числа, пропуски или размер)")
    if "id" not in data or data.id.duplicated().any():
        raise ValueError("Нужны уникальные идентификаторы наблюдений")

def bins_for(reference, n=10):
    if reference.min() == reference.max():
        value = float(reference[0]); return np.array([-np.inf, value, np.nextafter(value, np.inf), np.inf])
    return np.r_[-np.inf, np.unique(np.quantile(reference, np.arange(1,n)/n)), np.inf]

def psi(reference, current, n=10):
    reference, current = np.asarray(reference), np.asarray(current)
    if not len(reference) or not len(current) or not np.isfinite(reference).all() or not np.isfinite(current).all():
        raise ValueError("PSI: ожидаются непустые конечные значения")
    edges = bins_for(reference,n)
    P = np.histogram(reference, edges)[0]
    Q = np.histogram(current, edges)[0]
    P = (P+.5)/(P.sum()+.5*len(P))
    Q = (Q+.5)/(Q.sum()+.5*len(Q))
    return float(np.sum((Q-P)*np.log(Q/P)))

def drift_detected(scores, threshold):
    return any(s > threshold for s in scores)

def monitor(scenario, output=None):
    if scenario not in {"control", "drift", "current"}:
        raise ValueError("Допустимы control, drift, current")
    p = json.loads((ROOT / "configs/policy.json").read_text())
    reference = pd.read_csv(DATA / "baseline_train.csv")
    current = pd.read_csv(DATA / f"{scenario}.csv")
    for x in (reference,current):
        validate(x)
        if len(x) < p["min_batch"]:
            raise ValueError("Пакет меньше минимального")
    if set(reference.id) & set(current.id):
        raise ValueError("Текущий пакет пересекается с эталоном")
    results = []
    for c in p["monitor_features"]:
        a,b = reference[c],current[c]
        ks = ks_2samp(a,b)
        results.append({"feature":c,"psi":psi(a,b,p["psi_bins"]),"ks_statistic":float(ks.statistic),
            "ks_p":float(ks.pvalue),"mean_ref":float(a.mean()), "mean_current":float(b.mean()),
            "median_ref":float(a.median()),"median_current":float(b.median())})
    result = {"scenario":scenario,"threshold":p["drift_threshold"],"n_reference":len(reference),
              "n_current":len(current),"features":results,
              "trigger":drift_detected([x["psi"] for x in results],p["drift_threshold"])}
    folder = Path(output) if output else OUTPUT
    folder.mkdir(parents=True,exist_ok=True)
    (folder/f"drift_{scenario}.json").write_text(json.dumps(result,indent=2))
    pd.DataFrame(results).to_csv(folder/f"drift_{scenario}.csv",index=False)
    print(json.dumps(result,indent=2))
    return result

if __name__ == "__main__":
    x=argparse.ArgumentParser()
    x.add_argument("scenario", choices=["control","drift","current"])
    x.add_argument("--output")
    a=x.parse_args()
    monitor(a.scenario,a.output)
