"""Step 2: remove duplicates and IQR outliers, then correct labels (K-Means + rules).

data/processed/01_filtered.csv -> data/processed/02_cleaned.csv
"""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from src.config import CLEANED_FILE, FEATURES, FILTERED_FILE, SEED, TARGET


def iqr_bounds(series):
    q1, q3 = series.quantile([0.25, 0.75])
    return q1, q3, q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)


def remove_outliers(df):
    keep = pd.Series(True, index=df.index)
    for column in FEATURES:
        _, _, low, high = iqr_bounds(df[column])
        keep &= df[column].between(low, high)
    return df[keep].reset_index(drop=True)


def rule_label(row):
    score = sum([
        row.SystolicBP >= 140 or row.DiastolicBP >= 90,
        row.BS >= 9.0,
        row.BodyTemp <= 96 or row.BodyTemp >= 100,
        row.HeartRate <= 60 or row.HeartRate >= 100,
        row.Age <= 15 or row.Age >= 60,
    ])
    return "high risk" if score >= 5 else "mid risk" if score >= 3 else "low risk"


def correct_labels(df):
    """Change a label only if the cluster and the rules agree and the point is
    close to its cluster centre (distance below the 25th percentile)."""
    df = df.copy()
    scaled = StandardScaler().fit_transform(df[FEATURES])
    kmeans = KMeans(n_clusters=3, random_state=SEED, n_init=25)
    cluster = kmeans.fit_predict(scaled)
    order = df[FEATURES].groupby(cluster).mean().sum(axis=1).sort_values().index
    cluster_risk = dict(zip(order, ["low risk", "mid risk", "high risk"]))
    distance = kmeans.transform(scaled).min(axis=1)
    threshold = np.percentile(distance, 25)
    labels = []
    for i, row in enumerate(df.itertuples()):
        candidate = cluster_risk[cluster[i]]
        agree = distance[i] < threshold and candidate == rule_label(row)
        labels.append(candidate if agree else row.RiskLevel)
    df[TARGET] = labels
    return df


def clean_data(df):
    return correct_labels(remove_outliers(df.drop_duplicates()))


if __name__ == "__main__":
    out = clean_data(pd.read_csv(FILTERED_FILE))
    out.to_csv(CLEANED_FILE, index=False)
    print(f"{CLEANED_FILE.name}: {len(out)} rows", out[TARGET].value_counts().to_dict())
