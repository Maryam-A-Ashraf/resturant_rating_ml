"""
Main training pipeline script.
Run: python src/run_training.py
"""

import os
import sys
import pickle
import json
import logging

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess import preprocess
from train import train_all_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "dataset.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def main():
    logger.info("=" * 60)
    logger.info("RESTAURANT RATING PREDICTION - TRAINING PIPELINE")
    logger.info("=" * 60)

    # Step 1: Preprocess
    X_train, X_test, y_train, y_test, X_train_raw, X_test_raw, artifacts = preprocess(DATA_PATH)

    # Step 2: Train all models
    results, best_name, best_model = train_all_models(
        X_train, X_test, y_train, y_test, artifacts["feature_columns"]
    )

    # Step 3: Save preprocessing artifacts
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "wb") as f:
        pickle.dump(artifacts, f)

    # Step 4: Save test predictions for the dashboard
    import pandas as pd
    import numpy as np
    df_test = X_test_raw.copy()
    df_test["y_true"] = y_test.values
    df_test["y_pred"] = best_model.predict(X_test)
    df_test["residual"] = df_test["y_true"] - df_test["y_pred"]
    df_test.to_csv(os.path.join(MODELS_DIR, "test_predictions.csv"), index=False)

    # Step 5: Save full dataset info for dashboard
    artifacts["df_full"].to_csv(os.path.join(MODELS_DIR, "processed_data.csv"), index=False)

    logger.info("=" * 60)
    logger.info(f"TRAINING COMPLETE — Best Model: {best_name}")
    best_metrics = results[best_name]["metrics"]
    logger.info(f"  R²:   {best_metrics['R2']:.4f}")
    logger.info(f"  RMSE: {best_metrics['RMSE']:.4f}")
    logger.info(f"  MAE:  {best_metrics['MAE']:.4f}")
    logger.info("=" * 60)
    logger.info(f"Artifacts saved to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
