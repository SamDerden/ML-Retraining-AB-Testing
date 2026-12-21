"""Общий контракт данных, не импортирующий зависимости обучения."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.getenv("DATA_DIR", str(ROOT / "runtime/data")))
OUTPUT = Path(os.getenv("REPORT_DIR", str(ROOT / "reports/metrics")))
SEED = 42
FEATURES = ["LIMIT_BAL", "AGE", "PAY_0", *[f"PAY_{i}" for i in range(2, 7)],
            *[f"BILL_AMT{i}" for i in range(1, 7)], *[f"PAY_AMT{i}" for i in range(1, 7)]]
TARGET = "target"
