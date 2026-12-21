"""Загрузка UCI 350, устранение утечек и имитация сдвига состава потока."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from .common import DATA, OUTPUT, SEED, FEATURES

SOURCE = "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip"

def write_profile(source):
    """Агрегаты для EDA без публикации индивидуальных наблюдений."""
    numeric = source[FEATURES].describe().T
    numeric["missing"] = source[FEATURES].isna().sum()
    numeric["unique"] = source[FEATURES].nunique()
    numeric.index.name = "feature"
    numeric.to_csv(OUTPUT / "eda_numeric.csv")
    categorical = []
    for field in ("SEX", "EDUCATION", "MARRIAGE", "PAY_0", source.columns[-1]):
        for value, n in source[field].value_counts(dropna=False).sort_index().items():
            categorical.append({"feature":field,"value":value,"count":n,"share":n/len(source)})
    pd.DataFrame(categorical).to_csv(OUTPUT / "eda_categorical.csv", index=False)


def prepare(archive=None):
    if archive:
        raw = archive.read_bytes()
    else:
        with urlopen(SOURCE, timeout=60) as response:
            raw = response.read()
    with ZipFile(BytesIO(raw)) as z:
        name, = z.namelist()
        source = pd.read_excel(BytesIO(z.read(name)), header=1)
    y = source.columns[-1]
    d = source[["ID", *FEATURES, y]].rename(columns={"ID": "id", y: "target"})
    assert d.id.is_unique and set(d.target) == {0, 1}
    missing = d[FEATURES + ["target"]].isna().sum()
    assert not missing.any()
    dup_mask = d.duplicated(FEATURES, keep=False)
    conflict_count = int((d[dup_mask].groupby(FEATURES, dropna=False).target.nunique() > 1).sum())
    # Убираем все строки с повторяющимися модельными признаками, даже с разными метками.
    clean = d.loc[~dup_mask].copy()
    baseline, rest = train_test_split(clean, train_size=.30, stratify=clean.target, random_state=SEED)
    control, rest = train_test_split(rest, train_size=1/7, stratify=rest.target, random_state=SEED+1)
    retrain_pool, rest = train_test_split(rest, train_size=.4, stratify=rest.target, random_state=SEED+2)
    val_pool, ab_pool = train_test_split(rest, train_size=.30, stratify=rest.target, random_state=SEED+3)
    monitor_pool, retrain_pool = train_test_split(retrain_pool, train_size=1500, random_state=SEED+4)

    def shifted(pool, n, seed):
        # Меняется состав входящего потока, а не значения и не метки клиентов.
        # Вероятность отбора зависит только от входов, никогда от исхода.
        util = pool.BILL_AMT1.clip(lower=0) / pool.LIMIT_BAL.clip(lower=1)
        w = np.exp(1.6*(pool.AGE >= 40) + 2.5*(util >= .65) + 2.6*(pool.PAY_0 >= 1))
        return pool.sample(n=n, replace=False, weights=w, random_state=seed)

    partitions = {"baseline_train": baseline, "control": control,
        "drift": shifted(monitor_pool, 500, SEED+5),
        "retrain": shifted(retrain_pool, 4500, SEED+6),
        "validation": shifted(val_pool, 2400, SEED+7),
        "ab": shifted(ab_pool, 6800, SEED+8)}
    DATA.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_profile(source)
    ids = set()
    for name, split in partitions.items():
        assert not ids.intersection(split.id)
        ids.update(split.id)
        if name in {"control", "drift"}:
            # Мониторинг не видит исходов кредита.
            split = split.drop(columns="target")
        split.sort_values("id").to_csv(DATA / f"{name}.csv", index=False)
    meta = {"source": SOURCE, "doi": "10.24432/C55S3H", "license": "CC BY 4.0", "archive_sha256": sha256(raw).hexdigest(),
            "seed": SEED, "source_rows": len(source), "source_feature_count": len(source.columns)-2,
            "source_missing_cells": int(source.isna().sum().sum()), "source_default": int(d.target.sum()),
            "excluded_duplicate_rows": int(dup_mask.sum()), "conflicting_duplicate_groups": conflict_count,
            "retained_unique_rows": len(clean), "features": FEATURES, "unused_columns": ["ID", "SEX", "EDUCATION", "MARRIAGE"],
            "partitions": {k: {"rows":len(v), "defaults":int(v.target.sum()),
                "default_rate":float(v.target.mean()),
                "sha256_csv":sha256((DATA / f"{k}.csv").read_bytes()).hexdigest()} for k,v in partitions.items()}}
    (OUTPUT / "dataset.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("--archive", type=Path)
    prepare(p.parse_args().archive)
