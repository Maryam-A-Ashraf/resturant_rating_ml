"""
Model training with MLflow experiment tracking.
Trains multiple regression models and selects the best one.
"""

import numpy as np
import pandas as pd
import pickle
import os
import logging
import json

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def get_models():
    return {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(max_depth=8, random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
    }


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2, "y_pred": y_pred.tolist()}


def train_all_models(X_train, X_test, y_train, y_test, feature_columns):
    """Train all models, log metrics, return results dict."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    models = get_models()
    results = {}
    best_model = None
    best_r2 = -np.inf
    best_name = ""

    for name, model in models.items():
        logger.info(f"Training: {name}")

        # CV score on training set
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        model.fit(X_train, y_train)
        metrics = evaluate(model, X_test, y_test)
        metrics["CV_R2_mean"] = cv_mean
        metrics["CV_R2_std"] = cv_std

        logger.info(
            f"  {name}: R²={metrics['R2']:.4f}, RMSE={metrics['RMSE']:.4f}, "
            f"MAE={metrics['MAE']:.4f}, CV_R²={cv_mean:.4f}±{cv_std:.4f}"
        )

        # Feature importance (if available)
        if hasattr(model, "feature_importances_"):
            importances = dict(zip(feature_columns, model.feature_importances_.tolist()))
            metrics["feature_importances"] = importances
        elif hasattr(model, "coef_"):
            importances = dict(zip(feature_columns, model.coef_.tolist()))
            metrics["feature_importances"] = importances

        results[name] = {"model": model, "metrics": metrics}

        if metrics["R2"] > best_r2:
            best_r2 = metrics["R2"]
            best_model = model
            best_name = name

    logger.info(f"\nBest model: {best_name} (R²={best_r2:.4f})")

    # Save best model + all artifacts
    save_artifacts(best_model, best_name, results)

    return results, best_name, best_model


def save_artifacts(best_model, best_name, results):
    """Persist model and metrics to disk."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "wb") as f:
        pickle.dump(best_model, f)

    # Save metrics (without model objects)
    metrics_summary = {}
    for name, res in results.items():
        m = {k: v for k, v in res["metrics"].items() if k != "y_pred"}
        metrics_summary[name] = m

    with open(os.path.join(MODELS_DIR, "metrics_summary.json"), "w") as f:
        json.dump(metrics_summary, f, indent=2)

    logger.info(f"Saved best model ({best_name}) and metrics to {MODELS_DIR}")


def load_best_model():
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_metrics():
    path = os.path.join(MODELS_DIR, "metrics_summary.json")
    with open(path, "r") as f:
        return json.load(f)
