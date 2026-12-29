"""Rebuild the final model (the one the web app serves) and compare it with the
committed file. Use --save to overwrite models/final/.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

from src.config import FEATURES, FILTERED_FILE, MODELS_FINAL, SEED, TARGET, encode
from src.data.split_data import final_split


def train():
    df = pd.read_csv(FILTERED_FILE)
    y = encode(df[TARGET])
    scaler = StandardScaler().fit(df[FEATURES])      # fitted on all rows, as originally done
    x = scaler.transform(df[FEATURES])
    split = final_split(df)
    model = RandomForestClassifier(n_estimators=90, max_depth=13, random_state=SEED)
    model.fit(x[split["train"]], y[split["train"]])
    return scaler, model, x, y, split


if __name__ == "__main__":
    scaler, model, x, y, split = train()
    for part, rows in split.items():
        print(f"{part} accuracy: {accuracy_score(y[rows], model.predict(x[rows])):.4f} ({len(rows)} rows)")
    saved = joblib.load(MODELS_FINAL / "random_forest.pkl")
    same = len(saved.estimators_) == len(model.estimators_) and all(
        np.array_equal(a.tree_.threshold, b.tree_.threshold) and np.array_equal(a.tree_.feature, b.tree_.feature)
        for a, b in zip(saved.estimators_, model.estimators_))
    print("identical to committed model:", same)
    if "--save" in sys.argv:
        joblib.dump(model, MODELS_FINAL / "random_forest.pkl")
        joblib.dump(scaler, MODELS_FINAL / "scaler.pkl")
        print("saved to", MODELS_FINAL)
