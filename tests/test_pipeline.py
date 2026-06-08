"""
Unit tests for the restaurant rating ML pipeline.
Run: pytest tests/
"""

import sys
import os
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from preprocess import handle_missing, feature_engineering, encode_features, get_feature_columns


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "Restaurant ID": [1, 2, 3, 4],
        "Restaurant Name": ["A", "B", "C", "D"],
        "Country Code": [1, 1, 162, 162],
        "City": ["New Delhi", "New Delhi", "Makati City", "Makati City"],
        "Address": ["Addr A", "Addr B", "Addr C", "Addr D"],
        "Locality": ["L1", "L2", "L3", "L4"],
        "Locality Verbose": ["LV1", "LV2", "LV3", "LV4"],
        "Longitude": [77.19, 77.20, 121.02, 121.03],
        "Latitude": [28.57, 28.58, 14.56, 14.57],
        "Cuisines": ["North Indian", None, "Japanese", "Filipino"],
        "Average Cost for two": [500, 800, 1100, 2000],
        "Currency": ["INR", "INR", "PHP", "PHP"],
        "Has Table booking": ["Yes", "No", "Yes", "No"],
        "Has Online delivery": ["Yes", "No", "No", "No"],
        "Is delivering now": ["No", "No", "No", "No"],
        "Switch to order menu": ["No", "No", "No", "No"],
        "Price range": [2, 2, 3, 4],
        "Aggregate rating": [4.1, 0.0, 3.8, 4.5],
        "Rating color": ["Green", "White", "Green", "Dark Green"],
        "Rating text": ["Good", "Not rated", "Good", "Excellent"],
        "Votes": [120, 0, 314, 229],
    })


class TestHandleMissing:
    def test_removes_unrated(self, sample_df):
        result = handle_missing(sample_df)
        assert all(result["Aggregate rating"] > 0)
        assert len(result) == 3  # row with 0.0 removed

    def test_fills_cuisines(self, sample_df):
        result = handle_missing(sample_df)
        assert result["Cuisines"].isnull().sum() == 0


class TestFeatureEngineering:
    def test_num_cuisines(self, sample_df):
        df = handle_missing(sample_df)
        df = feature_engineering(df)
        # "Japanese" → 1 cuisine
        japanese_row = df[df["City"] == "Makati City"].iloc[0]
        assert japanese_row["Num_Cuisines"] == 1

    def test_log_transforms_non_negative(self, sample_df):
        df = handle_missing(sample_df)
        df = feature_engineering(df)
        assert (df["Log_Votes"] >= 0).all()
        assert (df["Log_Cost"] >= 0).all()


class TestEncodeFeatures:
    def test_binary_encoding(self, sample_df):
        df = handle_missing(sample_df)
        df = feature_engineering(df)
        df, encoders = encode_features(df, fit=True)
        assert df["Has Table booking"].isin([0, 1]).all()
        assert df["Has Online delivery"].isin([0, 1]).all()

    def test_city_encoded(self, sample_df):
        df = handle_missing(sample_df)
        df = feature_engineering(df)
        df, encoders = encode_features(df, fit=True)
        assert "City_enc" in df.columns
        assert "city" in encoders

    def test_cuisine_encoded(self, sample_df):
        df = handle_missing(sample_df)
        df = feature_engineering(df)
        df, encoders = encode_features(df, fit=True)
        assert "Cuisine_enc" in df.columns

    def test_unseen_city_in_inference(self, sample_df):
        df = handle_missing(sample_df)
        df = feature_engineering(df)
        df_train, encoders = encode_features(df, fit=True)

        # New data with an unseen city
        new_data = pd.DataFrame([{
            "Country Code": 1, "City": "UNSEEN_CITY_XYZ",
            "Cuisines": "North Indian", "Average Cost for two": 500,
            "Has Table booking": "No", "Has Online delivery": "No",
            "Is delivering now": "No", "Switch to order menu": "No",
            "Price range": 2, "Votes": 50,
            "Aggregate rating": 3.5,
            "Longitude": 77.19, "Latitude": 28.57,
        }])
        new_data = feature_engineering(new_data)
        new_data, _ = encode_features(new_data, encoders=encoders, fit=False)
        assert new_data["City_enc"].iloc[0] == -1  # unseen → -1


class TestFeatureColumns:
    def test_feature_list_complete(self):
        cols = get_feature_columns()
        expected = [
            "Country Code", "City_enc", "Cuisine_enc", "Num_Cuisines",
            "Log_Votes", "Log_Cost", "Price range",
            "Has Table booking", "Has Online delivery",
            "Is delivering now", "Switch to order menu",
            "Longitude", "Latitude",
        ]
        assert cols == expected


class TestEndToEnd:
    def test_full_preprocess_shape(self, sample_df, tmp_path):
        # Save temp CSV and run preprocess
        csv_path = tmp_path / "test.csv"
        sample_df.to_csv(csv_path, index=False)

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
        from preprocess import preprocess
        X_train, X_test, y_train, y_test, _, _, artifacts = preprocess(str(csv_path), test_size=0.4)

        assert X_train.shape[1] == len(get_feature_columns())
        assert len(y_train) + len(y_test) == 3  # 3 rated rows
