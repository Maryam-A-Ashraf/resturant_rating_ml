"""
Inference module — loads trained model and preprocessor for predictions.
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import get_feature_columns, encode_features, feature_engineering

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def load_pipeline():
    with open(os.path.join(MODELS_DIR, "best_model.pkl"), "rb") as f:
        model = pickle.load(f)
    with open(os.path.join(MODELS_DIR, "preprocessor.pkl"), "rb") as f:
        artifacts = pickle.load(f)
    return model, artifacts


def predict_single(input_dict: dict) -> float:
    """
    Predict rating for a single restaurant.
    input_dict should have keys matching raw feature names.
    """
    model, artifacts = load_pipeline()
    df = pd.DataFrame([input_dict])

    # Handle cuisines default
    if "Cuisines" not in df.columns:
        df["Cuisines"] = "Unknown"

    df = feature_engineering(df)
    df, _ = encode_features(df, encoders=artifacts["encoders"], fit=False)

    FEATURES = get_feature_columns()
    X = df[FEATURES]
    X_scaled = artifacts["scaler"].transform(X)

    return float(model.predict(X_scaled)[0])


if __name__ == "__main__":
    # Quick smoke test
    sample = {
        "Country Code": 1,
        "City": "New Delhi",
        "Cuisines": "North Indian, Chinese",
        "Average Cost for two": 500,
        "Has Table booking": "Yes",
        "Has Online delivery": "Yes",
        "Is delivering now": "No",
        "Switch to order menu": "No",
        "Price range": 2,
        "Votes": 150,
        "Longitude": 77.19,
        "Latitude": 28.57,
    }
    rating = predict_single(sample)
    print(f"Predicted Aggregate Rating: {rating:.2f}")
