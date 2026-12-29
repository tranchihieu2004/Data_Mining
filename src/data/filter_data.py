"""Step 1: normalise labels, drop male rows and Sex column, keep plausible values.

data/raw/maternal_health_risk_dirty.csv -> data/processed/01_filtered.csv
"""
import pandas as pd

from src.config import DIRTY_FILE, FILTERED_FILE, TARGET

RANGES = {"Age": (12, 55), "SystolicBP": (70, 200), "DiastolicBP": (40, 130),
          "BS": (2, 20), "BodyTemp": (80, 110), "HeartRate": (40, 170)}


def normalise_labels(labels):
    return labels.str.lower().str.strip().replace({"high": "high risk", "low": "low risk"})


def filter_data(df):
    df = df.copy()
    df[TARGET] = normalise_labels(df[TARGET])
    df = df[df["Sex"].str.lower() != "male"]
    df = df.drop(columns=["Sex", "Name"], errors="ignore")
    keep = pd.Series(True, index=df.index)
    for column, (low, high) in RANGES.items():
        keep &= df[column].between(low, high)     # missing values are dropped too
    return df[keep].reset_index(drop=True)


if __name__ == "__main__":
    out = filter_data(pd.read_csv(DIRTY_FILE))
    out.to_csv(FILTERED_FILE, index=False)
    print(f"{FILTERED_FILE.name}: {len(out)} rows")
