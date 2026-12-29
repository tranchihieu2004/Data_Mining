"""Evaluate the committed models on their test sets.

Output: results/models/*.csv and results/figures/models/*.png
"""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.config import (BALANCED_FILE, CLASSES, FEATURES, FIGURES, FILTERED_FILE, MODELS_EXP,
                        MODELS_FINAL, RESULTS_MODELS, TARGET, encode, save_table)
from src.data.split_data import experiment_split, final_split

OUT = FIGURES / "models"
CMAP = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#257de0", "#0d3f78"])


def predict(model, x):
    if isinstance(model, tf.keras.Model):
        return model.predict(x, verbose=0).argmax(axis=1)
    return model.predict(x)


def load_experiments():
    """Saved comparison models plus the data they were trained and tested on."""
    df = pd.read_csv(BALANCED_FILE)
    scaler = joblib.load(MODELS_EXP / "scaler.pkl")
    x = scaler.transform(df[FEATURES])
    split = experiment_split(df)
    split["train"] = np.concatenate([split["train"], split.pop("val")])
    fitted = {name: joblib.load(MODELS_EXP / f"{name}.pkl") for name in ("knn", "naive_bayes", "random_forest")}
    fitted["mlp"] = tf.keras.models.load_model(MODELS_EXP / "mlp.h5", compile=False)
    return df, fitted, scaler, x, encode(df[TARGET]), split


def vote(fitted, x):
    """KNN + Random Forest + MLP majority vote; a three-way tie goes to high risk."""
    all_votes = np.array([predict(fitted[n], x) for n in ("knn", "random_forest", "mlp")]).T
    result = []
    for votes in all_votes:
        values, counts = np.unique(votes, return_counts=True)
        result.append(0 if counts.max() == 1 and 0 in votes else values[counts.argmax()])
    return np.array(result)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    _, fitted, scaler, x, y, split = load_experiments()
    final_df = pd.read_csv(FILTERED_FILE)
    final_model = joblib.load(MODELS_FINAL / "random_forest.pkl")
    final_x = joblib.load(MODELS_FINAL / "scaler.pkl").transform(final_df[FEATURES])
    runs = [(f"experiment_{name}", model, x, y, split) for name, model in fitted.items()]
    runs.append(("final_random_forest", final_model, final_x, encode(final_df[TARGET]), final_split(final_df)))

    summary, matrices = [], {}
    for name, model, xa, ya, parts in runs:
        train, test = parts["train"], parts["test"]
        pred = predict(model, xa[test])
        report = classification_report(ya[test], pred, target_names=CLASSES, output_dict=True)
        summary.append({"model": name, "train_rows": len(train), "test_rows": len(test),
                        "train_accuracy": accuracy_score(ya[train], predict(model, xa[train])),
                        "test_accuracy": report["accuracy"],
                        "precision_macro": report["macro avg"]["precision"],
                        "recall_macro": report["macro avg"]["recall"],
                        "f1_macro": report["macro avg"]["f1-score"],
                        "recall_high_risk": report["high risk"]["recall"]})
        save_table(pd.DataFrame(report).T.drop(index="accuracy"), RESULTS_MODELS, f"report_{name}")
        matrices[name] = confusion_matrix(ya[test], pred)
        save_table(pd.DataFrame(matrices[name], index=[f"actual {c}" for c in CLASSES],
                                columns=[f"predicted {c}" for c in CLASSES]), RESULTS_MODELS, f"confusion_{name}")
    save_table(pd.DataFrame(summary), RESULTS_MODELS, "metrics_summary", index=False)
    print(pd.DataFrame(summary).to_string(index=False))

    test = split["test"]
    ensemble = pd.DataFrame([
        ("test set, scaled once (correct)", accuracy_score(y[test], vote(fitted, x[test]))),
        ("test set, scaled twice (bug in original script)", accuracy_score(y[test], vote(fitted, scaler.transform(x[test])))),
        ("all rows including training data", accuracy_score(y, vote(fitted, x))),
    ], columns=["evaluation", "accuracy"])
    save_table(ensemble, RESULTS_MODELS, "ensemble", index=False)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    for ax, (name, matrix) in zip(axes.flat, matrices.items()):
        ax.imshow(matrix, cmap=CMAP)
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, value, ha="center", va="center",
                    color="white" if value > matrix.max() * 0.45 else "black")
        ax.set_xticks(range(3), CLASSES, fontsize=8)
        ax.set_yticks(range(3), CLASSES, fontsize=8)
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("Predicted", fontsize=8)
        ax.set_ylabel("Actual", fontsize=8)
    axes.flat[-1].axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "confusion_matrices.png", dpi=150, facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, model, title in [(axes[0], final_model, "Final Random Forest"),
                             (axes[1], fitted["random_forest"], "Experiment Random Forest")]:
        order = np.argsort(model.feature_importances_)
        bars = ax.barh(np.array(FEATURES)[order], model.feature_importances_[order] * 100,
                       color="#257de0", height=0.6)
        ax.bar_label(bars, fmt="%.1f%%", fontsize=8, padding=3)
        ax.set(title=title, xlabel="Importance (%)", xlim=(0, 70))
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "feature_importance.png", dpi=150, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
