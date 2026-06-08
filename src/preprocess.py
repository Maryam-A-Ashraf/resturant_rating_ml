"""
Data preprocessing pipeline for Restaurant Rating Prediction.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
import logging
import os
import pickle

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

CATEGORICAL_BINARY = ["Has Table booking", "Has Online delivery", "Is delivering now", "Switch to order menu"]
TARGET = "Aggregate rating"
DROP_COLS = [
    "Restaurant ID", "Restaurant Name", "Address", "Locality",
    "Locality Verbose", "Rating color", "Rating text", "Currency",
]


def load_data(path: str) -> pd.DataFrame:
    logger.info(f"Loading data from {path}")
    df = pd.read_csv(path)
    logger.info(f"Loaded {len(df)} rows, {df.shape[1]} columns")
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Handling missing values")
    # Drop rows where target is 0 (Not Rated)
    df = df[df[TARGET] > 0].copy()
    # Fill missing cuisines with 'Unknown'
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")
    logger.info(f"After removing unrated rows: {len(df)} rows")
    return df


def encode_features(df: pd.DataFrame, encoders: dict = None, fit: bool = True):
    logger.info("Encoding features")

    # Binary Yes/No columns
    for col in CATEGORICAL_BINARY:
        df[col] = df[col].map({"Yes": 1, "No": 0}).fillna(0).astype(int)

    # Country Code — already numeric, keep as-is
    # City — label encode (high cardinality)
    if fit:
        encoders = {}
        le_city = LabelEncoder()
        df["City_enc"] = le_city.fit_transform(df["City"].astype(str))
        encoders["city"] = le_city

        # Top cuisine (first one listed)
        df["Primary_Cuisine"] = df["Cuisines"].apply(lambda x: x.split(",")[0].strip())
        le_cuisine = LabelEncoder()
        df["Cuisine_enc"] = le_cuisine.fit_transform(df["Primary_Cuisine"].astype(str))
        encoders["cuisine"] = le_cuisine
    else:
        le_city = encoders["city"]
        le_cuisine = encoders["cuisine"]
        # Handle unseen labels
        df["City_enc"] = df["City"].astype(str).apply(
            lambda x: le_city.transform([x])[0] if x in le_city.classes_ else -1
        )
        df["Primary_Cuisine"] = df["Cuisines"].apply(lambda x: x.split(",")[0].strip())
        df["Cuisine_enc"] = df["Primary_Cuisine"].astype(str).apply(
            lambda x: le_cuisine.transform([x])[0] if x in le_cuisine.classes_ else -1
        )

    return df, encoders


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    logger.info("Engineering features")
    # Number of cuisines offered
    df["Num_Cuisines"] = df["Cuisines"].apply(lambda x: len(x.split(",")) if isinstance(x, str) else 1)
    # Log-transform votes (skewed)
    df["Log_Votes"] = np.log1p(df["Votes"])
    # Log-transform cost (skewed)
    df["Log_Cost"] = np.log1p(df["Average Cost for two"])
    return df


def get_feature_columns():
    return [
        "Country Code", "City_enc", "Cuisine_enc", "Num_Cuisines",
        "Log_Votes", "Log_Cost", "Price range",
        "Has Table booking", "Has Online delivery",
        "Is delivering now", "Switch to order menu",
        "Longitude", "Latitude",
    ]


def preprocess(path: str, test_size: float = 0.2, random_state: int = 42):
    df = load_data(path)
    df = handle_missing(df)
    df = feature_engineering(df)
    df, encoders = encode_features(df, fit=True)

    FEATURES = get_feature_columns()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    logger.info(f"Train size: {X_train.shape}, Test size: {X_test.shape}")

    artifacts = {
        "encoders": encoders,
        "scaler": scaler,
        "feature_columns": FEATURES,
        "df_full": df,
    }

    return X_train_scaled, X_test_scaled, y_train, y_test, X_train, X_test, artifacts
