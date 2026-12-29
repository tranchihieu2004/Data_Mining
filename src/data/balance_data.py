"""Step 3: oversample mid/high risk by perturbing real rows upwards (not SMOTE).

data/processed/02_cleaned.csv -> data/processed/03_balanced_regenerated.csv

The committed 03_balanced.csv was generated without a random seed, so it cannot
be reproduced bit for bit. It is kept as is because the saved models were trained
on it; this script writes to a different file.
"""
import numpy as np
import pandas as pd

from src.config import CLEANED_FILE, PROCESSED, SEED, TARGET

COLUMNS = ["Age", "BS", "SystolicBP", "DiastolicBP", "BodyTemp", "HeartRate"]
MAX_INCREASE = {"Age": 5, "SystolicBP": 20, "DiastolicBP": 10, "BS": 5, "BodyTemp": 5, "HeartRate": 5}
CEILING = {
    "low risk": {"Age": 30, "BS": 9, "SystolicBP": 110, "DiastolicBP": 70, "BodyTemp": 99, "HeartRate": 75},
    "mid risk": {"Age": 45, "BS": 13, "SystolicBP": 130, "DiastolicBP": 85, "BodyTemp": 101, "HeartRate": 85},
    "high risk": {"Age": 55, "BS": 20, "SystolicBP": 180, "DiastolicBP": 120, "BodyTemp": 110, "HeartRate": 170},
}
SCALE = {"low risk": 0.1, "mid risk": 1.0, "high risk": 1.5}


def too_similar(sample, existing):
    """More than 4 of the 6 features equal to an existing row."""
    return ((existing[COLUMNS] == sample[COLUMNS]).sum(axis=1) > 4).any()


def synthesise(row, label, existing, trials=10):
    for _ in range(trials):
        new = row.copy()
        for column in COLUMNS:
            value, ceiling = row[column], CEILING[label][column]
            step = min(MAX_INCREASE[column] * SCALE[label], ceiling - value)
            if step <= 0:
                continue
            if column in ("BS", "BodyTemp"):
                new[column] = round(min(value + np.random.uniform(1, step), ceiling), 1)
            else:
                new[column] = min(value + np.random.randint(2, int(step) + 1), ceiling)
        if not too_similar(new, existing):
            return new
    return None


def balance_data(df):
    target = df[TARGET].value_counts().max()
    parts = []
    for label in df[TARGET].value_counts().index:
        group = df[df[TARGET] == label]
        existing = group.copy()
        for _ in range(target - len(group)):
            new = synthesise(group.sample(1, replace=True).iloc[0], label, existing)
            if new is not None:
                existing = pd.concat([existing, pd.DataFrame([new])], ignore_index=True)
        parts.append(existing)
    return pd.concat(parts, ignore_index=True)


if __name__ == "__main__":
    np.random.seed(SEED)
    out = balance_data(pd.read_csv(CLEANED_FILE))
    path = PROCESSED / "03_balanced_regenerated.csv"
    out.to_csv(path, index=False)
    print(f"{path.name}: {len(out)} rows", out[TARGET].value_counts().to_dict())
