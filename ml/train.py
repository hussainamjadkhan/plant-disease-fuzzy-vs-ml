"""
train.py

Train and evaluate ML classifiers on the UCI Soybean dataset.

Models: Random Forest, XGBoost, K-Nearest Neighbors.
Evaluation: accuracy, macro-F1, per-class report, confusion matrix,
            feature importance.

Usage:
    python -m ml.train          # from project root
    python ml/train.py          # also works
"""

import os
import sys
import json
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.load_soybean import load_soybean


def train_and_evaluate(save_dir="results", data=None):
    """
    Full ML pipeline: load data, train models, evaluate, save results.

    Parameters
    ----------
    save_dir : str
        Directory for output files.
    data : dict, optional
        Pre-loaded dataset from load_soybean(). If None, loads fresh.

    Returns
    -------
    dict  –  {model_name: {accuracy, macro_f1, model, report, ...}}
    """
    os.makedirs(save_dir, exist_ok=True)

    # ---- Load data ----
    if data is None:
        data = load_soybean()
    X_train, X_test = data["X_train"], data["X_test"]
    y_train, y_test = data["y_train"], data["y_test"]
    feature_names = data["feature_names"]
    class_names = data["class_names"]

    # Encode string labels to integers for XGBoost
    le = LabelEncoder()
    le.fit(class_names)
    y_train_enc = le.transform(y_train)
    y_test_enc = le.transform(y_test)

    # ---- Define models ----
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ),
        "KNN": KNeighborsClassifier(n_neighbors=5),
    }

    # Try to import XGBoost (optional dependency)
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            random_state=42,
            eval_metric="mlogloss",
            verbosity=0,
        )
    except ImportError:
        print("[ml] XGBoost not installed, skipping. pip install xgboost")

    # ---- Train and evaluate each model ----
    results = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\n{'=' * 50}")
        print(f"  Training: {name}")
        print(f"{'=' * 50}")

        # Use encoded labels for XGBoost, original for others
        if name == "XGBoost":
            yt, ytt = y_train_enc, y_test_enc
        else:
            yt, ytt = y_train, y_test

        # Train
        model.fit(X_train, yt)

        # Predict
        y_pred = model.predict(X_test)

        # Decode XGBoost predictions back to strings
        if name == "XGBoost":
            y_pred_labels = le.inverse_transform(y_pred)
            y_test_labels = y_test
        else:
            y_pred_labels = y_pred
            y_test_labels = y_test

        # Metrics
        acc = accuracy_score(y_test_labels, y_pred_labels)
        f1 = f1_score(y_test_labels, y_pred_labels, average="macro",
                      zero_division=0)
        report = classification_report(
            y_test_labels, y_pred_labels,
            output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_test_labels, y_pred_labels, labels=class_names)

        # Cross-validation accuracy
        cv_scores = cross_val_score(model, X_train, yt, cv=cv, scoring="accuracy")

        # Feature importance (tree-based models)
        feat_imp = None
        if hasattr(model, "feature_importances_"):
            feat_imp = dict(zip(feature_names, model.feature_importances_.tolist()))

        results[name] = {
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "cv_accuracy_mean": round(cv_scores.mean(), 4),
            "cv_accuracy_std": round(cv_scores.std(), 4),
            "report": report,
            "confusion_matrix": cm.tolist(),
            "feature_importance": feat_imp,
            "model": model,  # keep fitted model for SHAP / downstream use
        }

        print(f"  Accuracy     : {acc:.1%}")
        print(f"  Macro F1     : {f1:.1%}")
        print(f"  CV Accuracy  : {cv_scores.mean():.1%} +/- {cv_scores.std():.1%}")

    # ---- Save results ----
    # Save a JSON-serializable version
    save_data = {}
    for name, res in results.items():
        save_data[name] = {
            "accuracy": res["accuracy"],
            "macro_f1": res["macro_f1"],
            "cv_accuracy_mean": res["cv_accuracy_mean"],
            "cv_accuracy_std": res["cv_accuracy_std"],
            "feature_importance": res["feature_importance"],
        }

    results_path = os.path.join(save_dir, "ml_results.json")
    with open(results_path, "w") as f:
        json.dump(save_data, f, indent=2)
    print(f"\n[ml] Results saved to {results_path}")

    # ---- Generate plots ----
    _plot_results(results, class_names, feature_names, save_dir)

    return results


def _plot_results(results, class_names, feature_names, save_dir):
    """Generate comparison plots and save to results/."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("[ml] matplotlib/seaborn not installed, skipping plots.")
        return

    # ---- 1. Accuracy comparison bar chart ----
    fig, ax = plt.subplots(figsize=(8, 4))
    names = list(results.keys())
    accs = [results[n]["accuracy"] * 100 for n in names]
    f1s = [results[n]["macro_f1"] * 100 for n in names]

    x = np.arange(len(names))
    width = 0.35
    bars1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#4CAF50")
    bars2 = ax.bar(x + width / 2, f1s, width, label="Macro F1", color="#2196F3")

    ax.set_ylabel("Score (%)")
    ax.set_title("ML Model Performance on Soybean Disease Classification")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0, 105)
    ax.legend()

    for bar in bars1 + bars2:
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "ml_accuracy_comparison.png"), dpi=150)
    plt.close()
    print("[ml] Saved ml_accuracy_comparison.png")

    # ---- 2. Confusion matrices ----
    for name, res in results.items():
        cm = np.array(res["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(
            cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=class_names, yticklabels=class_names, ax=ax
        )
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"Confusion Matrix — {name}")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()

        fname = f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
        plt.savefig(os.path.join(save_dir, fname), dpi=150)
        plt.close()
        print(f"[ml] Saved {fname}")

    # ---- 3. Feature importance (best model) ----
    for name, res in results.items():
        if res["feature_importance"]:
            fi = res["feature_importance"]
            sorted_fi = sorted(fi.items(), key=lambda x: x[1], reverse=True)
            top_15 = sorted_fi[:15]

            fig, ax = plt.subplots(figsize=(10, 6))
            feat_labels = [f[0] for f in top_15]
            feat_values = [f[1] for f in top_15]
            ax.barh(range(len(top_15)), feat_values, color="#FF9800")
            ax.set_yticks(range(len(top_15)))
            ax.set_yticklabels(feat_labels)
            ax.invert_yaxis()
            ax.set_xlabel("Feature Importance")
            ax.set_title(f"Top 15 Features — {name}")
            plt.tight_layout()

            fname = f"feature_importance_{name.lower().replace(' ', '_')}.png"
            plt.savefig(os.path.join(save_dir, fname), dpi=150)
            plt.close()
            print(f"[ml] Saved {fname}")
            break  # Only plot for first model with feature importance


if __name__ == "__main__":
    train_and_evaluate()
