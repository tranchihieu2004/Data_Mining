"""Checks for data leakage and an estimate without it.

Output: results/models/check_*.csv and cv_without_leakage.csv
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import (CLEANED_FILE, FEATURES, FILTERED_FILE, MODELS_FINAL, RESULTS_MODELS,
                        SEED, TARGET, encode, save_table)
from src.data.split_data import final_split
from src.evaluation.evaluate_models import load_experiments, predict


def synthetic_mask(balanced):
    """In each class block of 03_balanced.csv the real rows come first."""
    real = pd.read_csv(CLEANED_FILE)[TARGET].value_counts()
    return (balanced.groupby(TARGET).cumcount() >= balanced[TARGET].map(real)).to_numpy()


def duplicate_leakage():
    df = pd.read_csv(FILTERED_FILE)
    split, y = final_split(df), encode(df[TARGET])
    model = joblib.load(MODELS_FINAL / "random_forest.pkl")
    x = joblib.load(MODELS_FINAL / "scaler.pkl").transform(df[FEATURES])
    keys = list(df[FEATURES + [TARGET]].itertuples(index=False, name=None))
    train_keys = {keys[i] for i in split["train"]}
    seen = np.array([keys[i] in train_keys for i in split["test"]])
    pred = model.predict(x[split["test"]])
    return pd.DataFrame([{"test_rows_that_are": name, "rows": int(mask.sum()),
                          "accuracy": accuracy_score(y[split["test"]][mask], pred[mask])}
                         for name, mask in [("copies of a training row", seen), ("not seen in training", ~seen)]])


def real_vs_synthetic():
    df, fitted, _, x, y, split = load_experiments()
    mask = synthetic_mask(df)[split["test"]]
    rows = []
    for name, ids in [("real", split["test"][~mask]), ("synthetic", split["test"][mask])]:
        rows.append({"test_rows_that_are": name, "rows": len(ids),
                     **{m: accuracy_score(y[ids], predict(model, x[ids])) for m, model in fitted.items()}})
    return pd.DataFrame(rows)


def cross_validation():
    """Real rows only, duplicates removed, original labels, scaler fitted per fold."""
    df = pd.read_csv(FILTERED_FILE).drop_duplicates().reset_index(drop=True)
    y, groups = encode(df[TARGET]), df.groupby(FEATURES).ngroup()
    candidates = {
        "majority class": None,
        "logistic regression": LogisticRegression(max_iter=1000),
        "knn (k=9)": KNeighborsClassifier(9),
        "naive bayes": GaussianNB(),
        "random forest (140 trees, depth 3)": RandomForestClassifier(140, max_depth=3, min_samples_split=10, random_state=SEED),
        "random forest (90 trees, depth 13)": RandomForestClassifier(90, max_depth=13, random_state=SEED),
    }
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in candidates.items():
        scores = []
        for a, b in folds.split(df[FEATURES], y, groups):
            if model is None:
                pred = np.full(len(b), np.bincount(y[a]).argmax())
            else:
                pred = make_pipeline(StandardScaler(), model).fit(df[FEATURES].iloc[a], y[a]).predict(df[FEATURES].iloc[b])
            scores.append((accuracy_score(y[b], pred), f1_score(y[b], pred, average="macro"),
                           recall_score(y[b], pred, labels=[0], average="macro")))
        acc, f1, recall = np.mean(scores, axis=0)
        rows.append({"model": name, "accuracy": acc, "accuracy_std": np.std([s[0] for s in scores]),
                     "f1_macro": f1, "recall_high_risk": recall, "rows": len(df)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    for name, table in [("check_duplicate_leakage", duplicate_leakage()),
                        ("check_real_vs_synthetic", real_vs_synthetic()),
                        ("cv_without_leakage", cross_validation())]:
        save_table(table, RESULTS_MODELS, name, index=False)
        print(f"\n{name}\n{table.to_string(index=False)}")
