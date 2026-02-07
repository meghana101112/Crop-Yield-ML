# config.py - All project settings and paths in one place

import os

# Project paths
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Dataset file (downloaded from Kaggle)
DATASET_PATH = os.path.join(DATA_DIR, "yield_df.csv")

# Saved model and preprocessor paths
MODEL_PATH = os.path.join(RESULTS_DIR, "model.joblib")
PREPROCESSOR_PATH = os.path.join(RESULTS_DIR, "preprocessor.joblib")
METRICS_PATH = os.path.join(RESULTS_DIR, "metrics.txt")

# Column names from the dataset
TARGET_COLUMN = "hg/ha_yield"

CATEGORICAL_FEATURES = [
    "Area",     # country name
    "Item",     # crop type
]

NUMERICAL_FEATURES = [
    "Year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
]

ALL_FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

# Training settings
RANDOM_STATE = 42       # for reproducibility
TEST_SIZE = 0.2         # 80-20 train-test split
CV_FOLDS = 5            # 5-fold cross validation
