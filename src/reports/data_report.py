"""Describe the data at every stage.

Output: results/data/*.csv and results/figures/data/*.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import (BALANCED_FILE, CLEANED_FILE, DIRTY_FILE, FEATURES, FIGURES, FILTERED_FILE,
                        ORDER, RESULTS_DATA, SPLITS, TARGET, UCI_FILE, save_table)
from src.data.clean_data import iqr_bounds, remove_outliers
from src.data.filter_data import RANGES, normalise_labels
from src.evaluation.robustness_checks import synthetic_mask

OUT = FIGURES / "data"
COLOR = {"low risk": "#257de0", "mid risk": "#00b894", "high risk": "#f47230"}


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def tidy(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    uci, raw = pd.read_csv(UCI_FILE), pd.read_csv(DIRTY_FILE)
    filtered, cleaned, balanced = (pd.read_csv(p) for p in (FILTERED_FILE, CLEANED_FILE, BALANCED_FILE))
    stages = {"0_uci": uci, "1_raw": raw, "2_filtered": filtered, "3_cleaned": cleaned, "4_balanced": balanced}

    overview = []
    for name, df in stages.items():
        save_table(df.head(), RESULTS_DATA, f"head_{name}", index=False)
        save_table(df.describe().T, RESULTS_DATA, f"describe_{name}")
        save_table(pd.DataFrame({"dtype": df.dtypes.astype(str), "missing": df.isna().sum(),
                                 "missing_pct": (df.isna().mean() * 100).round(2), "unique": df.nunique()}),
                   RESULTS_DATA, f"info_{name}")
        overview.append({"stage": name, "rows": len(df), "columns": df.shape[1],
                         "missing_cells": int(df.isna().sum().sum()),
                         "duplicate_rows": int(df.duplicated(FEATURES + [TARGET]).sum())})
    save_table(pd.DataFrame(overview), RESULTS_DATA, "overview", index=False)

    changes = [{"column": c, "cells_changed": int((uci[c].astype(float) != raw[c].astype(float)).sum())} for c in FEATURES]
    changes.append({"column": "RiskLevel (spelling)", "cells_changed": int((uci[TARGET] != raw[TARGET]).sum())})
    changes.append({"column": "RiskLevel (meaning)", "cells_changed": int((uci[TARGET] != normalise_labels(raw[TARGET])).sum())})
    save_table(pd.DataFrame(changes), RESULTS_DATA, "raw_vs_uci", index=False)

    male = raw.Sex.str.lower().eq("male")
    rules = [{"rule": "Sex = male", "rows": int(male.sum())}]
    for column, (low, high) in RANGES.items():
        values = raw.loc[~male, column]
        rules.append({"rule": f"{column} outside [{low}, {high}]", "rows": int(((values < low) | (values > high)).sum())})
        if values.isna().any():
            rules.append({"rule": f"{column} missing", "rows": int(values.isna().sum())})
    rules.append({"rule": "total rows removed", "rows": len(raw) - len(filtered)})
    save_table(pd.DataFrame(rules), RESULTS_DATA, "filter_rules", index=False)

    dedup = filtered.drop_duplicates()
    bounds = []
    for column in FEATURES:
        q1, q3, low, high = iqr_bounds(dedup[column])
        bounds.append({"feature": column, "q1": q1, "q3": q3, "lower": low, "upper": high,
                       "rows_outside": int((~dedup[column].between(low, high)).sum())})
    save_table(pd.DataFrame(bounds), RESULTS_DATA, "iqr_bounds", index=False)

    steps = {"raw": normalise_labels(raw[TARGET]), "filtered": filtered[TARGET], "deduplicated": dedup[TARGET],
             "iqr": remove_outliers(dedup)[TARGET], "relabelled": cleaned[TARGET], "balanced": balanced[TARGET]}
    dist = pd.DataFrame({k: v.value_counts() for k, v in steps.items()}).loc[ORDER].T
    dist["total"] = dist.sum(axis=1)
    save_table(dist.rename_axis("step"), RESULTS_DATA, "class_distribution")

    mask = synthetic_mask(balanced)
    share = pd.DataFrame({"real": balanced[~mask][TARGET].value_counts(),
                          "synthetic": balanced[mask][TARGET].value_counts()}).loc[ORDER].fillna(0).astype(int)
    share["synthetic_pct"] = (share.synthetic / (share.real + share.synthetic) * 100).round(1)
    save_table(share.rename_axis("class"), RESULTS_DATA, "real_vs_synthetic")

    splits = []
    for path in sorted(SPLITS.glob("*.csv")):
        part = pd.read_csv(path)
        splits.append({"split": path.stem, "rows": len(part), **{c: int((part[TARGET] == c).sum()) for c in ORDER}})
    save_table(pd.DataFrame(splits), RESULTS_DATA, "splits", index=False)

    scaled = StandardScaler().fit_transform(balanced[FEATURES])
    save_table(pd.DataFrame(scaled[:5], columns=FEATURES), RESULTS_DATA, "head_5_scaled", index=False)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = np.arange(len(dist))
    for i, label in enumerate(ORDER):
        ax.bar_label(ax.bar(x + (i - 1) * 0.27, dist[label], 0.25, color=COLOR[label], label=label),
                     fontsize=8, padding=2)
    ax.set_xticks(x, dist.index)
    ax.set(ylabel="Rows", title="Class distribution after each step")
    ax.legend(frameon=False)
    tidy(ax)
    save(fig, "class_distribution.png")

    for name, frame, title in [("histograms_raw.png", raw, "Raw data"),
                               ("histograms_balanced.png", balanced, "Balanced data")]:
        fig, axes = plt.subplots(2, 3, figsize=(11, 6))
        for ax, column in zip(axes.flat, FEATURES):
            ax.hist(frame[column].dropna(), bins=30, color="#257de0", edgecolor="white")
            ax.set_title(column, fontsize=10)
            tidy(ax)
        fig.suptitle(title)
        fig.tight_layout()
        save(fig, name)

    fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
    for ax, column in zip(axes.flat, FEATURES):
        boxes = ax.boxplot([balanced.loc[balanced[TARGET] == c, column] for c in ORDER],
                           tick_labels=ORDER, patch_artist=True)
        for patch, label in zip(boxes["boxes"], ORDER):
            patch.set_facecolor(COLOR[label])
        for line in boxes["medians"]:
            line.set_color("black")
        ax.set_title(column, fontsize=10)
        tidy(ax)
    fig.suptitle("Features by class (balanced data)")
    fig.tight_layout()
    save(fig, "boxplots_by_class.png")

    diverging = LinearSegmentedColormap.from_list("div", ["#ec4647", "#f0f0ee", "#257de0"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, frame, title in [(axes[0], filtered, "Filtered"), (axes[1], balanced, "Balanced")]:
        corr = frame[FEATURES].corr().to_numpy()
        image = ax.imshow(corr, cmap=diverging, vmin=-1, vmax=1)
        for (i, j), value in np.ndenumerate(corr):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(value) > 0.8 else "black")
        ax.set_xticks(range(6), FEATURES, rotation=45, fontsize=8)
        ax.set_yticks(range(6), FEATURES, fontsize=8)
        ax.set_title(title)
    fig.colorbar(image, ax=axes, shrink=0.8, label="Correlation")
    save(fig, "correlation.png")

    points = PCA(n_components=2).fit_transform(scaled)
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for label in ORDER:
        chosen = (balanced[TARGET] == label).to_numpy()
        ax.scatter(*points[chosen].T, s=18, alpha=0.7, color=COLOR[label], label=label)
    ax.set(xlabel="PC1", ylabel="PC2", title="PCA of the balanced data")
    ax.legend(frameon=False)
    tidy(ax)
    save(fig, "pca_balanced.png")
    print(pd.DataFrame(overview).to_string(index=False))


if __name__ == "__main__":
    main()
