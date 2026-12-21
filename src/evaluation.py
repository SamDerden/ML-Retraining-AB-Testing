"""Metrics and preregistered decision policy for the independent-label replay."""
import math

import numpy as np
from scipy import stats
from sklearn import metrics as sk

ALPHA = 0.05
MIN_PER_ARM = 2500
SEED = 42


def safe_ratio(k, n):
    return float(k / n) if n else None


def economic_outcomes(y, pred):
    y = np.asarray(y)
    pred = np.asarray(pred)
    return np.where(pred == 0, np.where(y == 0, 100.0, -500.0), 0.0)


def group_metrics(frame):
    ok = frame[frame.http_status.eq(200)]
    labeled = ok[ok.target.notna()]
    y = labeled.target.to_numpy(dtype=int)
    h = labeled.prediction.to_numpy(dtype=int)
    vals = labeled.probability.to_numpy(dtype=float)
    tn, fp, fn, tp = sk.confusion_matrix(y, h, labels=[0, 1]).ravel()
    latency = ok.latency_ms.to_numpy(dtype=float)
    n = len(y)
    return {
        "n": n, "requests": len(frame), "errors": int(fp + fn),
        "http_errors": len(frame) - len(ok), "missing_labels": len(ok) - n,
        "accuracy": safe_ratio(tn + tp, n), "precision": safe_ratio(tp, tp + fp),
        "recall": safe_ratio(tp, tp + fn), "f1": safe_ratio(2*tp, 2*tp + fp + fn),
        "roc_auc": float(sk.roc_auc_score(y, vals)) if len(np.unique(y)) == 2 else None,
        "fpr": safe_ratio(fp, fp + tn), "fnr": safe_ratio(fn, fn + tp),
        "mean_latency_ms": float(np.mean(latency)) if len(latency) else None,
        "p95_latency_ms": float(np.percentile(latency, 95)) if len(latency) else None,
        "http_error_rate": safe_ratio(len(frame)-len(ok), len(frame)),
        "approval_rate": safe_ratio(tn + fn, n),
        "approved_default_rate": safe_ratio(fn, tn + fn),
        "reliable_approval_rate": safe_ratio(tn, tn + fp),
        "reliable_rejected_rate": safe_ratio(fp, tn + fp),
        "risk_approved_rate": safe_ratio(fn, fn + tp),
        "revenue_proxy": safe_ratio(100*tn - 500*fn, n),
        "ecl_proxy": safe_ratio(500*fn, n),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def f1_bootstrap(a, b, reps=2000):
    """The multinomial draw is exactly the same bootstrap of confusion cells."""
    rng = np.random.default_rng(SEED)
    values = []
    observed = []
    for group in (a, b):
        counts = np.asarray(group["confusion_matrix"]).ravel()
        tn, fp, fn, tp = counts
        den = 2*tp + fp + fn
        if not counts.sum() or not den or not (tp + fn) or not (tn + fp):
            return None, None, None, None
        observed.append(2*tp/den)
        _, rf, rn, rt = rng.multinomial(counts.sum(), counts/counts.sum(), size=reps).T
        den = (2*rt+rf+rn)
        values.append(np.divide(2*rt, den, out=np.zeros(reps), where=den != 0))
    diffs = values[1] - values[0]
    low, high = np.quantile(diffs, [0.025, 0.975])
    p = min(1.0, 2 * min(((diffs <= 0).sum()+1)/(reps+1), ((diffs >= 0).sum()+1)/(reps+1)))
    return float(observed[1]-observed[0]), float(low), float(high), float(p)


def stats_record(name, method, h0, h1, a, b, effect=None, statistic=None, p=None, low=None, high=None, caveat=None):
    decision = "H0 отклоняется" if p is not None and p < ALPHA else ("Нет оснований отклонить H0" if p is not None else "Не оценено")
    return dict(name=name, method=method, h0=h0, h1=h1, n_A=a, n_B=b, effect=effect,
                statistic=statistic, p_value=p, ci95_low=low, ci95_high=high,
                alpha=ALPHA, decision=decision, caveat=caveat)


def wilson(k, n):
    z = stats.norm.ppf(.975)
    phat = k/n
    den = 1+z*z/n
    center = (phat + z*z/(2*n))/den
    margin = z/den * math.sqrt(phat*(1-phat)/n + z*z/(4*n*n))
    return center-margin, center+margin


def inference_statistics(frames, groups, b_pct):
    a, b = [groups[g] for g in "AB"]
    na, nb = a["n"], b["n"]
    eff, low, high, p = f1_bootstrap(a, b)
    primary = stats_record("F1", "Independent bootstrap (2000)", "F1 B = F1 A", "F1 B ≠ F1 A", na, nb, eff, eff, p, low, high, "Интервал эффекта определяет решение.")
    categorical = stats_record("Accuracy", "Pearson chi-square; Newcombe–Wilson CI", "Accuracy B = Accuracy A", "Accuracy B ≠ Accuracy A", na, nb)
    if na and nb:
        ka, kb = na-a["errors"], nb-b["errors"]
        raw = np.array([[ka, a["errors"]], [kb, b["errors"]]])
        if np.all(raw.sum(axis=0) > 0):
            chi, p_chi, _, expected = stats.chi2_contingency(raw, correction=False)
            pa, pb = ka/na, kb/nb
            al, au = wilson(ka, na)
            bl, bu = wilson(kb, nb)
            low_acc = pb-pa-math.hypot(pb-bl, au-pa)
            high_acc = pb-pa+math.hypot(bu-pb, pa-al)
            caveat = None if expected.min() >= 5 else "Ожидаемая частота <5; χ² только описательно."
            categorical = stats_record("Accuracy", "Pearson chi-square; Newcombe–Wilson CI", "Accuracy B = Accuracy A", "Accuracy B ≠ Accuracy A", na, nb, pb-pa, float(chi), float(p_chi), low_acc, high_acc, caveat)
    business = stats_record("Revenue proxy", "Welch t-test", "Средний результат B = A", "Средний результат B ≠ A", na, nb)
    if min(na, nb) >= 2:
        outcomes = []
        for g in "AB":
            rows = frames[g][frames[g].target.notna()]
            outcomes.append(economic_outcomes(rows.target, rows.prediction))
        if sum(float(np.var(x)) for x in outcomes) > 0:
            res = stats.ttest_ind(outcomes[1], outcomes[0], equal_var=False)
            ci = res.confidence_interval(.95)
            business = stats_record("Revenue proxy", "Welch t-test", "Средний результат B = A", "Средний результат B ≠ A", na, nb,
                                    b["revenue_proxy"]-a["revenue_proxy"], float(res.statistic), float(res.pvalue), float(ci.low), float(ci.high),
                                    "Условные единицы на заявку; не фактическая выручка.")
    cnt = np.array([a["requests"], b["requests"]])
    sr = stats_record("SRM", "Pearson goodness-of-fit", f"Доля B = {b_pct}%", f"Доля B ≠ {b_pct}%", *map(int, cnt))
    if cnt.sum() and 0 < b_pct < 100:
        srm = stats.chisquare(cnt, f_exp=cnt.sum()*np.array([100-b_pct, b_pct])/100)
        low_srm, high_srm = wilson(int(cnt[1]), int(cnt.sum()))
        sr = stats_record("SRM", "Pearson goodness-of-fit; Wilson CI", f"Доля B = {b_pct}%", f"Доля B ≠ {b_pct}%", *map(int, cnt),
                          float(cnt[1]/cnt.sum()-b_pct/100), float(srm.statistic), float(srm.pvalue),
                          low_srm-b_pct/100, high_srm-b_pct/100)
        sr["caveat"] = "Эффект и границы интервала выражены как отклонение доли B от целевой."
    return [primary, categorical, business, sr]


def decide(groups, tests, versions, study, b_pct, integrity=True):
    a, b = [groups[g] for g in "AB"]
    f1, _, business, srm = tests
    ci_l, ci_h = f1["ci95_low"], f1["ci95_high"]
    guardrails = dict(
        minimum_sample=min(a["n"], b["n"]) >= MIN_PER_ARM,
        class_present=all(g["recall"] is not None and g["fpr"] is not None for g in (a,b)),
        srm_pass=srm["p_value"] is not None and srm["p_value"] >= ALPHA,
        labels_complete=not (a["missing_labels"] or b["missing_labels"]),
        no_fnr_regression=a["fnr"] is not None and b["fnr"] is not None and b["fnr"] - a["fnr"] <= 0.05,
        api_stable=all(g["http_error_rate"] is not None and g["http_error_rate"] <= .01 for g in (a,b)),
        latency_ok=a["p95_latency_ms"] is not None and b["p95_latency_ms"] is not None and b["p95_latency_ms"] <= min(250., a["p95_latency_ms"]+100),
        positive_business=business["effect"] is not None and business["effect"] > 0,
        version_integrity=bool(integrity and versions.get("A") and versions.get("B") and versions["A"] != versions["B"]),
    )
    essential = ["minimum_sample", "class_present", "srm_pass", "labels_complete", "version_integrity"]
    violations = [k for k in essential if not guardrails[k]]
    hard = [k for k in ("no_fnr_regression", "api_stable", "latency_ok") if not guardrails[k]]
    if violations or ci_l is None:
        decision, reason = "INCONCLUSIVE", "Недостаточно валидных данных или нарушен протокол: " + (", ".join(violations) or "F1 не определён")
    elif ci_h < 0 or hard or (business["ci95_high"] is not None and business["ci95_high"] < 0):
        decision, reason = "KEEP", "Оставить A: деградация или нарушение защитных условий" + (": " + ", ".join(hard) if hard else ".")
    elif ci_l > 0 and guardrails["positive_business"]:
        decision, reason = "PROMOTE", "Подтверждён рост F1, защитные условия выполнены, учебный бизнес-эффект положителен."
    else:
        decision, reason = "INCONCLUSIVE", "Преимущество B не подтверждено по совместному критерию F1 и бизнес-эффекта. A остаётся активной."
    return dict(decision=decision, reason=reason, versions=versions, study=study, b_pct=b_pct, primary=f1, guardrails=guardrails, min_per_arm=MIN_PER_ARM)


def comparison(groups):
    a, b = [groups[g] for g in "AB"]
    lower = {"errors", "fpr", "fnr", "mean_latency_ms", "p95_latency_ms", "http_error_rate", "approved_default_rate", "reliable_rejected_rate", "risk_approved_rate", "ecl_proxy", "http_errors", "missing_labels"}
    neutral = {"n", "requests", "approval_rate", "errors", "http_errors", "missing_labels"}
    rows = []
    for key in a:
        if key == "confusion_matrix":
            continue
        v, w = a[key], b[key]
        diff = None if v is None or w is None else float(w-v)
        rel = None if diff is None or v == 0 else diff/abs(v)
        conclusion = ("Нет оценки" if diff is None else "Равно" if math.isclose(diff, 0, abs_tol=1e-12) else "Описательно" if key in neutral else "B лучше" if ((diff < 0) == (key in lower)) else "A лучше")
        rows.append(dict(metric=key, A=v, B=w, delta=diff, relative_delta=rel, conclusion=conclusion))
    return rows
