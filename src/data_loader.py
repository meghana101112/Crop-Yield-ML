# data_loader.py - Loads and validates the crop yield dataset

import os
import pandas as pd
from src.config import DATASET_PATH, ALL_FEATURES, TARGET_COLUMN


def load_dataset(path=None):
    """Load the CSV dataset and check if all required columns are present."""
    if path is None:
        path = DATASET_PATH

    # Check if file exists
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"\nDataset not found at: {path}\n"
            f"\nPlease download 'yield_df.csv' from Kaggle and place it in the data/ folder."
            f"\nLink: https://www.kaggle.com/datasets/patelris/crop-yield-prediction-dataset"
        )

    df = pd.read_csv(path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Kaggle CSVs sometimes have an extra index column, so dropping it
    unnamed_cols = [c for c in df.columns if "Unnamed" in c]
    if unnamed_cols:
        df = df.drop(columns=unnamed_cols)
        print(f"  Dropped index column(s): {unnamed_cols}")

    # Make sure all the columns we need are there
    expected_columns = set(ALL_FEATURES + [TARGET_COLUMN])
    actual_columns = set(df.columns)
    missing = expected_columns - actual_columns

    if missing:
        raise ValueError(
            f"Missing expected columns: {missing}\n"
            f"Found columns: {list(df.columns)}"
        )

    print(f"All expected columns present.")
    return df


def summarize_dataset(df):
    """Print a quick summary of the dataset."""
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)

    print(f"\nShape: {df.shape[0]} rows x {df.shape[1]} columns")

    print(f"\nColumn types:")
    print(df.dtypes.to_string())

    print(f"\nMissing values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  None — dataset is complete.")
    else:
        print(missing[missing > 0].to_string())

    print(f"\nNumerical statistics:")
    print(df.describe().round(2).to_string())

    print(f"\nCategorical value counts:")
    for col in ["Area", "Item"]:
        if col in df.columns:
            print(f"\n  {col}: {df[col].nunique()} unique values")
            print(f"  Top 5: {df[col].value_counts().head().to_dict()}")

    print(f"\nFirst 5 rows:")
    print(df.head().to_string())
    print("=" * 60)
