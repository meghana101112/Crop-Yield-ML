# evaluate.py - Model evaluation on test set
# Computes MAE, RMSE, R2 and generates evaluation plots

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import RESULTS_DIR, METRICS_PATH, TARGET_COLUMN


def evaluate_model(model, X_test, y_test, model_name, feature_names=None):
    """Evaluate the trained model and generate plots. Returns a dict of metrics."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    y_pred = model.predict(X_test)

    # Calculate metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    metrics = {"MAE": mae, "RMSE": rmse, "R2": r2}

    # Print results
    print("\n--- Model Evaluation (Test Set) ---")
    print(f"  Model: {model_name}")
    print(f"  MAE  = {mae:.4f}  (average error in hg/ha)")
    print(f"  RMSE = {rmse:.4f}  (penalizes large errors more)")
    print(f"  R²   = {r2:.4f}  (1.0 = perfect, 0.0 = useless)")

    print(f"\n  Interpretation:")
    print(f"    On average, predictions are off by {mae:.2f} hg/ha.")
    if r2 > 0.8:
        print(f"    The model explains {r2*100:.1f}% of yield variance — strong performance.")
    elif r2 > 0.5:
        print(f"    The model explains {r2*100:.1f}% of yield variance — moderate performance.")
    else:
        print(f"    The model explains only {r2*100:.1f}% of yield variance — weak performance.")

    # Save metrics and generate plots
    _save_metrics(metrics, model_name)
    _plot_predicted_vs_actual(y_test, y_pred, model_name)
    _plot_residuals(y_test, y_pred, model_name)

    if feature_names is not None:
        _plot_feature_importance(model, feature_names, model_name)

    return metrics


def _save_metrics(metrics, model_name):
    """Save metrics to a text file."""
    with open(METRICS_PATH, "w") as f:
        f.write("=" * 50 + "\n")
        f.write(f"MODEL EVALUATION RESULTS\n")
        f.write(f"Model: {model_name}\n")
        f.write("=" * 50 + "\n\n")

        for name, value in metrics.items():
            f.write(f"{name}: {value:.4f}\n")

        f.write(f"\n--- What these metrics mean ---\n")
        f.write(f"MAE:  Average prediction error in hg/ha.\n")
        f.write(f"RMSE: Like MAE but penalizes large errors more heavily.\n")
        f.write(f"R²:   Proportion of variance explained (1.0 = perfect).\n")

    print(f"  Metrics saved to: {METRICS_PATH}")


def _plot_predicted_vs_actual(y_test, y_pred, model_name):
    """Scatter plot: predicted vs actual values. Points near diagonal = good."""
    plt.figure(figsize=(7, 7))
    plt.scatter(y_test, y_pred, alpha=0.5, edgecolors="k", linewidth=0.5, s=30)

    # Perfect prediction line
    min_val = min(y_test.min(), y_pred.min())
    max_val = max(y_test.max(), y_pred.max())
    plt.plot([min_val, max_val], [min_val, max_val], "r--", linewidth=2, label="Perfect prediction")

    plt.xlabel("Actual Yield (hg/ha)")
    plt.ylabel("Predicted Yield (hg/ha)")
    plt.title(f"Predicted vs Actual — {model_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "predicted_vs_actual.png"), dpi=150)
    plt.close()
    print("  Saved: predicted_vs_actual.png")


def _plot_residuals(y_test, y_pred, model_name):
    """Residual plot: errors should be randomly scattered around zero."""
    residuals = y_test - y_pred

    plt.figure(figsize=(8, 5))
    plt.scatter(y_pred, residuals, alpha=0.5, edgecolors="k", linewidth=0.5, s=30)
    plt.axhline(y=0, color="r", linestyle="--", linewidth=2)
    plt.xlabel("Predicted Yield (hg/ha)")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title(f"Residual Plot — {model_name}")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "residuals.png"), dpi=150)
    plt.close()
    print("  Saved: residuals.png")


def _plot_feature_importance(model, feature_names, model_name):
    """Bar chart of feature importances (works for tree-based and linear models)."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        title = "Feature Importance (Gini/Split-based)"
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_)
        title = "Feature Importance (|Coefficient|)"
    else:
        print("  Feature importance not available for this model type.")
        return

    # Sort by importance (highest first)
    indices = np.argsort(importances)[::-1]
    top_n = min(15, len(feature_names))

    plt.figure(figsize=(10, 6))
    plt.barh(
        range(top_n),
        importances[indices[:top_n]],
        color="steelblue",
        edgecolor="black",
    )
    plt.yticks(range(top_n), [feature_names[i] for i in indices[:top_n]])
    plt.xlabel("Importance")
    plt.title(f"{title} — {model_name}")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
    plt.close()
    print("  Saved: feature_importance.png")

    # Print top 5 features
    print(f"\n  Top 5 features:")
    for i in range(min(5, len(feature_names))):
        idx = indices[i]
        print(f"    {i+1}. {feature_names[idx]:30s} = {importances[idx]:.4f}")
