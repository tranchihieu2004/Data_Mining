"""Shared paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
SPLITS = ROOT / "data" / "splits"
MODELS_FINAL = ROOT / "models" / "final"
MODELS_EXP = ROOT / "models" / "experiments"
MODELS_RETRAINED = ROOT / "models" / "retrained"
RESULTS_DATA = ROOT / "results" / "data"
RESULTS_MODELS = ROOT / "results" / "models"
FIGURES = ROOT / "results" / "figures"

UCI_FILE = RAW / "uci_maternal_health_risk.csv"
DIRTY_FILE = RAW / "maternal_health_risk_dirty.csv"
FILTERED_FILE = PROCESSED / "01_filtered.csv"
CLEANED_FILE = PROCESSED / "02_cleaned.csv"
BALANCED_FILE = PROCESSED / "03_balanced.csv"

FEATURES = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
TARGET = "RiskLevel"
CLASSES = ["high risk", "low risk", "mid risk"]   # LabelEncoder order: 0, 1, 2
ORDER = ["low risk", "mid risk", "high risk"]     # display order
SEED = 42


def encode(labels):
    return labels.map({name: i for i, name in enumerate(CLASSES)}).to_numpy()


def save_table(frame, folder, name, index=True):
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / f"{name}.csv", index=index, float_format="%.6g")
