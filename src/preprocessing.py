# preprocessing.py - Data preprocessing using sklearn pipelines
# Handles encoding categorical features, scaling numerical features,
# and splitting data into train/test sets

import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from src.config import (
    TARGET_COLUMN, CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES, RANDOM_STATE, TEST_SIZE, PREPROCESSOR_PATH,
    RESULTS_DIR,
)


def preprocess(df):
    """
    Preprocess the dataset:
    - Separate features and target
    - Train-test split (done before fitting to avoid data leakage)
    - Apply StandardScaler to numerical cols and OneHotEncoder to categorical cols
    - Save the fitted preprocessor for prediction time
    """
    print("\n--- Preprocessing Data ---")

    # Separate features (X) and target (y)
    X = df[CATEGORICAL_FEATURES + NUMERICAL_FEATURES].copy()
    y = df[TARGET_COLUMN].copy()

    # Drop rows where target is missing
    valid_mask = y.notna()
    if (~valid_mask).sum() > 0:
        print(f"  Dropped {(~valid_mask).sum()} rows with missing target values.")
    X = X[valid_mask]
    y = y[valid_mask]

    # Train-test split - done BEFORE preprocessing to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )
    print(f"  Train size: {X_train.shape[0]} | Test size: {X_test.shape[0]}")

    # Numerical pipeline: fill missing values with median, then scale
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    # Categorical pipeline: fill missing with most frequent, then one-hot encode
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    # ColumnTransformer applies different transformations to different column types
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, NUMERICAL_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )

    # Fit on training data only, then transform both sets
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get feature names after one-hot encoding
    feature_names = _get_feature_names(preprocessor)
    print(f"  Total features after encoding: {len(feature_names)}")

    # Save preprocessor so we can use it during prediction
    os.makedirs(RESULTS_DIR, exist_ok=True)
    joblib.dump(preprocessor, PREPROCESSOR_PATH)
    print(f"  Preprocessor saved to: {PREPROCESSOR_PATH}")

    return X_train_processed, X_test_processed, y_train, y_test, preprocessor, feature_names


def _get_feature_names(preprocessor):
    """Extract feature names from a fitted ColumnTransformer."""
    names = []

    for name, transformer, columns in preprocessor.transformers_:
        if name == "num":
            names.extend(columns)
        elif name == "cat":
            encoder = transformer.named_steps["encoder"]
            names.extend(encoder.get_feature_names_out(columns).tolist())

    return names
