# main.py - Main entry point for the Crop Yield Prediction pipeline
#
# Usage:
#   python main.py              # Run full pipeline
#   python main.py --eda        # EDA only
#   python main.py --train      # Train + evaluate only
#   python main.py --predict    # Run example prediction

import argparse
import sys
import os

# Make sure src imports work
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_loader import load_dataset, summarize_dataset
from src.eda import run_eda
from src.preprocessing import preprocess
from src.train import train_and_select
from src.evaluate import evaluate_model
from src.predict import predict_from_dict


def run_full_pipeline():
    """Run the complete pipeline: load -> EDA -> preprocess -> train -> evaluate."""
    print("=" * 60)
    print("  CROP YIELD PREDICTION — Full Pipeline")
    print("=" * 60)

    # Step 1: Load data
    df = load_dataset()
    summarize_dataset(df)

    # Step 2: EDA
    run_eda(df)

    # Step 3: Preprocess
    X_train, X_test, y_train, y_test, preprocessor, feature_names = preprocess(df)

    # Step 4: Train models
    best_model, best_name, cv_results = train_and_select(X_train, y_train)

    # Step 5: Evaluate
    metrics = evaluate_model(best_model, X_test, y_test, best_name, feature_names)

    # Done
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)
    print(f"  Best model : {best_name}")
    print(f"  Test MAE   : {metrics['MAE']:.4f} hg/ha")
    print(f"  Test R²    : {metrics['R2']:.4f}")
    print(f"  Results in : results/")
    print("=" * 60)


def run_eda_only():
    """Run EDA only."""
    print("Running EDA only...\n")
    df = load_dataset()
    summarize_dataset(df)
    run_eda(df)
    print("\nEDA complete. Check results/ for plots.")


def run_train_only():
    """Run training + evaluation only."""
    print("Running training + evaluation...\n")
    df = load_dataset()

    X_train, X_test, y_train, y_test, preprocessor, feature_names = preprocess(df)
    best_model, best_name, cv_results = train_and_select(X_train, y_train)
    evaluate_model(best_model, X_test, y_test, best_name, feature_names)


def run_predict_example():
    """Run an example prediction using the saved model."""
    print("Running example prediction...\n")

    sample = {
        "Area": "India",
        "Item": "Rice, paddy",
        "Year": 2013,
        "average_rain_fall_mm_per_year": 1083.0,
        "pesticides_tonnes": 36172.0,
        "avg_temp": 24.0,
    }

    print("Input:")
    for key, value in sample.items():
        print(f"  {key}: {value}")

    prediction = predict_from_dict(sample)
    print(f"\nPredicted yield: {prediction:.2f} hg/ha")


def main():
    parser = argparse.ArgumentParser(
        description="Crop Yield Prediction ML Pipeline"
    )
    parser.add_argument("--eda", action="store_true", help="Run EDA only")
    parser.add_argument("--train", action="store_true", help="Run training + evaluation only")
    parser.add_argument("--predict", action="store_true", help="Run example prediction")

    args = parser.parse_args()

    if args.eda:
        run_eda_only()
    elif args.train:
        run_train_only()
    elif args.predict:
        run_predict_example()
    else:
        run_full_pipeline()


if __name__ == "__main__":
    main()
