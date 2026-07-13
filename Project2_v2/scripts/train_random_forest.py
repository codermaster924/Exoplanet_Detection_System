"""
train_random_forest.py
-------------------------
Loads a labeled feature CSV (default: data/synthetic_training_set.csv,
produced by generate_training_set.py) and trains the Random Forest with
GroupKFold cross-validation by star_id, saves the fitted model + scaler,
and writes a feature-importance bar chart so you can sanity-check which
engineered features are actually driving decisions.

Use --data-csv to point this at a different file -- e.g. the real-data
set produced by generate_real_training_set.py:

    python scripts/train_random_forest.py
    python scripts/train_random_forest.py --data-csv data/real_training_set.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import classification as clf
from feature_extraction import FEATURE_NAMES

DEFAULT_DATA_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "synthetic_training_set.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
OUTPUTS_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def main():
    parser = argparse.ArgumentParser(description="Train the Random Forest classifier")
    parser.add_argument("--data-csv", type=str, default=DEFAULT_DATA_CSV,
                         help="Labeled feature CSV to train on (default: synthetic training set)")
    args = parser.parse_args()

    if not os.path.exists(args.data_csv):
        raise FileNotFoundError(
            f"{args.data_csv} not found. Run `python scripts/generate_training_set.py` "
            "(synthetic) or `python scripts/generate_real_training_set.py` (real TOI data) first."
        )

    df = pd.read_csv(args.data_csv)
    feature_dicts = df[FEATURE_NAMES].to_dict(orient="records")
    labels = df["label"].tolist()
    groups = df["star_id"].tolist()

    print(f"Training on {args.data_csv} ({len(df)} rows, classes: {sorted(set(labels))})")

    model, scaler = clf.train_random_forest(
        feature_dicts, labels, groups=groups, n_estimators=400, n_splits=5
    )

    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, "rf_classifier.joblib")
    scaler_path = os.path.join(MODELS_DIR, "feature_scaler.joblib")
    clf.save_model(model, scaler, model_path, scaler_path)
    print(f"Saved model -> {model_path}")
    print(f"Saved scaler -> {scaler_path}")

    importances = model.feature_importances_
    order = importances.argsort()[::-1]
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8, 9))
    ax.barh([FEATURE_NAMES[i] for i in order][::-1], importances[order][::-1], color="#2980b9")
    ax.set_xlabel("Random Forest feature importance")
    ax.set_title("Which engineered features drive the classifier?")
    fig.tight_layout()
    importance_plot_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
    fig.savefig(importance_plot_path, dpi=150)
    print(f"Saved feature importance plot -> {importance_plot_path}")


if __name__ == "__main__":
    main()
