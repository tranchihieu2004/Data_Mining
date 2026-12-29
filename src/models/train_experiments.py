"""Model comparison on the balanced data: KNN, Naive Bayes, Random Forest, MLP,
plus a Logistic Regression baseline.

Retrained models go to models/retrained/ so the committed ones are not touched.
Note: hyperparameters are selected on the test set (original method).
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from tensorflow.keras import callbacks, layers, models

from src.config import (BALANCED_FILE, FEATURES, FIGURES, MODELS_RETRAINED,
                        RESULTS_MODELS, SEED, TARGET, encode, save_table)
from src.data.clean_data import remove_outliers
from src.data.split_data import experiment_split


def search(values, build, name, x_train, y_train, x_test, y_test):
    """Try each value, plot the curve and return the first best one."""
    scores = [accuracy_score(y_test, build(v).fit(x_train, y_train).predict(x_test)) for v in values]
    best = values[int(np.argmax(scores))]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(list(values), scores, marker="o", color="#257de0")
    ax.axvline(best, color="#666666", linestyle="--", label=f"best = {best}")
    ax.set(xlabel=name, ylabel="Test accuracy", title=f"Accuracy vs. {name}")
    ax.legend(frameon=False)
    fig.savefig(FIGURES / "tuning" / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    return best


def logistic_baseline(df):
    data = remove_outliers(df.drop_duplicates())
    x = StandardScaler().fit_transform(data[FEATURES])
    a, b, c, d = train_test_split(x, encode(data[TARGET]), test_size=0.2, random_state=SEED,
                                  stratify=encode(data[TARGET]))
    return accuracy_score(d, LogisticRegression(max_iter=1000).fit(a, c).predict(b)), len(d)


def main():
    (FIGURES / "tuning").mkdir(parents=True, exist_ok=True)
    MODELS_RETRAINED.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(BALANCED_FILE)
    y = encode(df[TARGET])
    scaler = StandardScaler().fit(df[FEATURES])
    x = scaler.transform(df[FEATURES])
    split = experiment_split(df)
    train = np.concatenate([split["train"], split["val"]])
    data = (x[train], y[train], x[split["test"]], y[split["test"]])

    k = search(range(3, 30, 2), lambda v: KNeighborsClassifier(v), "knn_k", *data)
    params = {"random_state": SEED}
    for name, values in [("n_estimators", range(120, 201, 10)), ("max_depth", range(2, 21)),
                         ("min_samples_split", range(2, 21)), ("min_samples_leaf", range(1, 21))]:
        params[name] = search(values, lambda v: RandomForestClassifier(**params, **{name: v}),
                              f"rf_{name}", *data)

    fitted = {"knn": KNeighborsClassifier(k), "naive_bayes": GaussianNB(),
              "random_forest": RandomForestClassifier(**params)}
    rows = []
    for name, model in fitted.items():
        model.fit(data[0], data[1])
        joblib.dump(model, MODELS_RETRAINED / f"{name}.pkl")
        rows.append((name, accuracy_score(data[3], model.predict(data[2])), len(data[3])))

    mlp = models.Sequential([layers.Input(shape=(len(FEATURES),))])
    for units, rate in [(128, 0.3), (64, 0.2), (32, 0.1)]:
        for layer in (layers.Dense(units, activation="relu"), layers.BatchNormalization(), layers.Dropout(rate)):
            mlp.add(layer)
    mlp.add(layers.Dense(3, activation="softmax"))
    mlp.compile(optimizer=tf.keras.optimizers.Adam(0.001), loss="categorical_crossentropy",
                metrics=["accuracy"])
    history = mlp.fit(data[0], tf.keras.utils.to_categorical(data[1], 3), epochs=300, batch_size=42,
                      validation_split=0.2, verbose=0,
                      callbacks=[callbacks.EarlyStopping(patience=40, restore_best_weights=True)])
    mlp.save(MODELS_RETRAINED / "mlp.h5")
    rows.append(("mlp", accuracy_score(data[3], mlp.predict(data[2], verbose=0).argmax(axis=1)), len(data[3])))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key in zip(axes, ["accuracy", "loss"]):
        ax.plot(history.history[key], color="#257de0", label="train")
        ax.plot(history.history[f"val_{key}"], color="#f47230", label="validation")
        ax.set(xlabel="Epoch", ylabel=key)
        ax.legend(frameon=False)
    fig.savefig(FIGURES / "tuning" / "mlp_training.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    accuracy, size = logistic_baseline(df)
    rows.append(("logistic_regression (own split)", accuracy, size))
    joblib.dump(scaler, MODELS_RETRAINED / "scaler.pkl")
    joblib.dump(LabelEncoder().fit(df[TARGET]), MODELS_RETRAINED / "label_encoder.pkl")

    table = pd.DataFrame(rows, columns=["model", "test_accuracy", "test_rows"])
    save_table(table, RESULTS_MODELS, "retrain_accuracy", index=False)
    save_table(pd.DataFrame([{"knn_k": k, **params}]), RESULTS_MODELS, "selected_hyperparameters", index=False)
    print(table.to_string(index=False))
    print("KNN k =", k, "| RF", params)


if __name__ == "__main__":
    main()
