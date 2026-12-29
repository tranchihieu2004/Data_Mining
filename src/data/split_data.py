"""Train / validation / test splits used by every script.

Writes the splits to data/splits/.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import BALANCED_FILE, FILTERED_FILE, SEED, SPLITS, TARGET, encode


def final_split(df):
    """Final model: 70/30 stratified on 01_filtered.csv."""
    train, test = train_test_split(np.arange(len(df)), test_size=0.3, random_state=SEED,
                                   stratify=encode(df[TARGET]))
    return {"train": train, "test": test}


def experiment_split(df):
    """Model comparison: 80/20 stratified on 03_balanced.csv.
    Keras takes the last 20% of the training part as validation (MLP only)."""
    train, test = train_test_split(np.arange(len(df)), test_size=0.2, random_state=SEED,
                                   stratify=encode(df[TARGET]))
    cut = int(len(train) * 0.8)
    return {"train": train[:cut], "val": train[cut:], "test": test}


if __name__ == "__main__":
    SPLITS.mkdir(parents=True, exist_ok=True)
    for name, path, split in [("final", FILTERED_FILE, final_split),
                              ("experiments", BALANCED_FILE, experiment_split)]:
        df = pd.read_csv(path)
        for part, rows in split(df).items():
            df.iloc[rows].to_csv(SPLITS / f"{name}_{part}.csv", index=False)
            print(f"{name}_{part}.csv: {len(rows)} rows")
