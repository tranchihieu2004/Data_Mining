"""Reproduce data, checks and results:  python run_pipeline.py [--retrain]"""
import subprocess
import sys

STEPS = ["src.data.filter_data", "src.data.clean_data", "src.data.split_data",
         "src.models.train_final_model", "src.evaluation.evaluate_models",
         "src.evaluation.robustness_checks", "src.reports.data_report"]
if "--retrain" in sys.argv:
    STEPS.insert(4, "src.models.train_experiments")

for step in STEPS:
    print(f"\n=== {step}", flush=True)
    subprocess.run([sys.executable, "-m", step], check=True)
