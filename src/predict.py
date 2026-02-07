# predict.py - Prediction module
# Loads the saved model and preprocessor to make predictions on new data

import os
import joblib
import pandas as pd
import numpy as np

from src.config import (
    MODEL_PATH, PREPROCESSOR_PATH,
    CATEGORICAL_FEATURES, NUMERICAL_FEATURES,
)


def load_artifacts():
    """Load saved model and preprocessor from disk."""
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run training first: python main.py"
        )
    if not os.path.isfile(PREPROCESSOR_PATH):
        raise FileNotFoundError(
            f"Preprocessor not found at {PREPROCESSOR_PATH}. Run training first: python main.py"
        )

    model = joblib.load(MODEL_PATH)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor


def predict_from_dict(sample_dict):
    """Predict yield for a single sample given as a dictionary."""
    model, preprocessor = load_artifacts()

    df = pd.DataFrame([sample_dict])
    X_processed = preprocessor.transform(df)
    return model.predict(X_processed)[0]


def predict_from_csv(csv_path):
    """Predict yield for all rows in a CSV file."""
    model, preprocessor = load_artifacts()

    df = pd.read_csv(csv_path)
    X_processed = preprocessor.transform(df)
    return model.predict(X_processed)


# Standalone usage example
if __name__ == "__main__":
    print("=" * 50)
    print("CROP YIELD PREDICTION — Example")
    print("=" * 50)

    sample = {
        "Area": "India",
        "Item": "Rice, paddy",
        "Year": 2013,
        "average_rain_fall_mm_per_year": 1083.0,
        "pesticides_tonnes": 36172.0,
        "avg_temp": 24.0,
    }

    print(f"\nInput features:")
    for key, value in sample.items():
        print(f"  {key}: {value}")

    prediction = predict_from_dict(sample)
    print(f"\nPredicted yield: {prediction:.2f} hg/ha")
