# train.py - Model training module
# Phase 1: Compare 4 models with cross-validation
# Phase 2: Tune top 2 models using RandomizedSearchCV
# Phase 3: Select best model and save it

import numpy as np
import joblib
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, RandomizedSearchCV

from src.config import RANDOM_STATE, CV_FOLDS, MODEL_PATH, RESULTS_DIR
import os


def get_models():
    """Return a dictionary of all candidate models."""
    return {
        "Linear Regression": LinearRegression(),

        "Ridge Regression": Ridge(
            alpha=1.0,
            random_state=RANDOM_STATE,
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=None,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=4,
            random_state=RANDOM_STATE,
        ),
    }


# Hyperparameter search spaces for tuning (Phase 2)
TUNING_PARAMS = {
    "Ridge Regression": {
        "alpha": [0.01, 0.1, 1.0, 10.0, 100.0],
    },

    "Random Forest": {
        "n_estimators": [100, 200, 300, 500],
        "max_depth": [10, 20, 30, None],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
    },

    "Gradient Boosting": {
        "n_estimators": [100, 200, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1, 0.2],
        "max_depth": [3, 4, 5, 6],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "subsample": [0.8, 0.9, 1.0],
    },
}


def train_and_select(X_train, y_train):
    """
    Train all models, tune the best ones, and return the final best model.
    Returns: best_model, best_name, cv_results
    """

    # Phase 1: Baseline comparison using cross-validation
    print("\n--- Phase 1: Baseline Model Comparison ---")
    print(f"  Using {CV_FOLDS}-fold cross-validation\n")

    models = get_models()
    cv_results = {}

    for name, model in models.items():
        scores = cross_val_score(
            model, X_train, y_train,
            cv=CV_FOLDS,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )

        mae_scores = -scores
        mean_mae = mae_scores.mean()
        std_mae = mae_scores.std()

        cv_results[name] = {
            "mean_mae": mean_mae,
            "std_mae": std_mae,
            "all_scores": mae_scores,
        }

        print(f"  {name:25s} | MAE = {mean_mae:.4f} (+/- {std_mae:.4f})")

    # Phase 2: Hyperparameter tuning on top 2 models
    print("\n--- Phase 2: Hyperparameter Tuning (Top 2 Models) ---")

    # Sort by MAE (lowest first) and pick top 2
    ranked = sorted(cv_results.items(), key=lambda x: x[1]["mean_mae"])
    top_2_names = [name for name, _ in ranked[:2]]

    print(f"  Tuning: {top_2_names}\n")

    tuned_results = {}

    for name in top_2_names:
        if name not in TUNING_PARAMS:
            # Linear Regression has no hyperparameters to tune
            print(f"  {name:25s} | No hyperparameters to tune (skipped)")
            tuned_results[name] = {
                "mean_mae": cv_results[name]["mean_mae"],
                "model": models[name],
                "best_params": "default",
            }
            continue

        print(f"  Tuning {name}...")

        base_model = models[name]
        param_distributions = TUNING_PARAMS[name]

        # RandomizedSearchCV tries random combinations instead of all of them
        search = RandomizedSearchCV(
            base_model,
            param_distributions=param_distributions,
            n_iter=20,
            cv=CV_FOLDS,
            scoring="neg_mean_absolute_error",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        search.fit(X_train, y_train)

        tuned_mae = -search.best_score_
        baseline_mae = cv_results[name]["mean_mae"]
        improvement = baseline_mae - tuned_mae

        tuned_results[name] = {
            "mean_mae": tuned_mae,
            "model": search.best_estimator_,
            "best_params": search.best_params_,
        }

        print(f"  {name:25s} | Tuned MAE = {tuned_mae:.4f} "
              f"(was {baseline_mae:.4f}, improved by {improvement:.4f})")
        print(f"  {'':25s} | Best params: {search.best_params_}")

    # Phase 3: Select the best model overall
    print("\n--- Phase 3: Final Model Selection ---")

    best_name = min(tuned_results, key=lambda k: tuned_results[k]["mean_mae"])
    best_model = tuned_results[best_name]["model"]
    best_params = tuned_results[best_name]["best_params"]

    print(f"  Best model: {best_name}")
    print(f"  Best MAE:   {tuned_results[best_name]['mean_mae']:.4f}")
    print(f"  Params:     {best_params}")

    # Retrain on full training data
    best_model.fit(X_train, y_train)

    # Save model to disk
    os.makedirs(RESULTS_DIR, exist_ok=True)
    joblib.dump(best_model, MODEL_PATH)
    print(f"  Model saved to: {MODEL_PATH}")

    return best_model, best_name, cv_results
