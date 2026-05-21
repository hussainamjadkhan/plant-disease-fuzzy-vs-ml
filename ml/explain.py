"""
explain.py

SHAP explainability analysis for trained ML models.

Generates:
  - SHAP summary (beeswarm) plots for tree-based models
  - SHAP bar plots (mean |SHAP| per feature)
  - SHAP force plot for a representative sample per disease class
  - Feature-level SHAP values for downstream comparison with fuzzy rules

Usage:
    Called by compare.py after training, or standalone:
        python -m ml.explain
"""

import os
import sys
import json
import numpy as np
import warnings

# Suppress the verbose SHAP warnings
warnings.filterwarnings("ignore", category=FutureWarning)


def run_shap_analysis(models, X_train, X_test, y_test, feature_names,
                      class_names, save_dir="results"):
    """
    Run SHAP TreeExplainer on tree-based models and generate plots.

    Parameters
    ----------
    models : dict
        {model_name: fitted sklearn/xgboost model}. Only tree-based models
        (those with feature_importances_) are analyzed.
    X_train : np.ndarray
        Training data (used as background for SHAP).
    X_test : np.ndarray
        Test data to explain.
    y_test : np.ndarray
        True labels for test data.
    feature_names : list[str]
        Feature names matching columns of X_train/X_test.
    class_names : list[str]
        Sorted list of class label strings.
    save_dir : str
        Directory to save plots and data.

    Returns
    -------
    dict with SHAP analysis results:
        - mean_shap_importance: {model_name: {feature: mean_abs_shap}}
        - force_plot_samples: list of sample indices used for force plots
    """
    try:
        import shap
    except ImportError:
        print("[explain] shap not installed. pip install shap")
        return None

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[explain] matplotlib not installed, skipping SHAP plots.")
        return None

    os.makedirs(save_dir, exist_ok=True)

    results = {
        "mean_shap_importance": {},
        "force_plot_samples": [],
    }

    for model_name, model in models.items():
        # Only analyze tree-based models
        if not hasattr(model, "feature_importances_"):
            print(f"[explain] Skipping {model_name} (not tree-based)")
            continue

        print(f"\n[explain] Running SHAP analysis for {model_name}...")

        # Use a subsample of training data as background for speed
        bg_size = min(100, len(X_train))
        bg_indices = np.random.RandomState(42).choice(
            len(X_train), bg_size, replace=False
        )
        background = X_train[bg_indices]

        # Create explainer
        explainer = shap.TreeExplainer(model, background)

        # Compute SHAP values for test set
        shap_values = explainer.shap_values(X_test)

        # shap_values shape depends on SHAP version and model:
        #   - SHAP <0.40: list of 2D arrays, one per class
        #   - SHAP >=0.50: 3D numpy array (n_classes, n_samples, n_features)
        #   - Binary/regression: 2D array (n_samples, n_features)
        # Normalize to consistent format.

        shap_arr = np.array(shap_values)
        is_multiclass = shap_arr.ndim == 3
        n_features = len(feature_names)

        if is_multiclass:
            # SHAP 0.51 returns (n_samples, n_features, n_classes)
            # Older versions may return (n_classes, n_samples, n_features)
            # Detect by checking which axis matches n_features
            if shap_arr.shape[1] == n_features:
                # Shape: (n_samples, n_features, n_classes)
                # Average |SHAP| across classes (axis=2), then samples (axis=0)
                shap_abs_mean = np.mean(np.abs(shap_arr), axis=2)  # (n_samples, n_features)
            else:
                # Shape: (n_classes, n_samples, n_features)
                shap_abs_mean = np.mean(np.abs(shap_arr), axis=0)  # (n_samples, n_features)
        else:
            # shape: (n_samples, n_features)
            shap_abs_mean = np.abs(shap_arr)

        # Mean absolute SHAP per feature (global importance) -> 1D, length n_features
        mean_shap_per_feature = np.mean(shap_abs_mean, axis=0)
        shap_importance = {
            feature_names[i]: round(float(mean_shap_per_feature[i]), 6)
            for i in range(len(feature_names))
        }
        results["mean_shap_importance"][model_name] = shap_importance

        # ---- Plot 1: SHAP Bar Plot (mean |SHAP| per feature) ----
        sorted_idx = np.argsort(mean_shap_per_feature)[::-1][:15]
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(
            range(len(sorted_idx)),
            mean_shap_per_feature[sorted_idx][::-1],
            color="#6C5CE7",
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_yticks(range(len(sorted_idx)))
        ax.set_yticklabels([feature_names[i] for i in sorted_idx][::-1])
        ax.set_xlabel("Mean |SHAP value|")
        ax.set_title(f"SHAP Feature Importance — {model_name}")
        plt.tight_layout()

        bar_path = os.path.join(
            save_dir, f"shap_bar_{model_name.lower().replace(' ', '_')}.png"
        )
        plt.savefig(bar_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[explain] Saved {os.path.basename(bar_path)}")

        # ---- Plot 2: SHAP Summary (Beeswarm) Plot ----
        fig, ax = plt.subplots(figsize=(12, 8))
        # Use mean-absolute values for a clean bar-style summary
        shap.summary_plot(
            shap_abs_mean, X_test,
            feature_names=feature_names,
            plot_type="bar",
            max_display=15,
            show=False,
        )

        summary_path = os.path.join(
            save_dir,
            f"shap_summary_{model_name.lower().replace(' ', '_')}.png",
        )
        plt.savefig(summary_path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"[explain] Saved {os.path.basename(summary_path)}")

        # ---- Plot 3: Force plots for representative samples ----
        # Pick one correctly-classified sample per covered disease class
        # (up to 6 examples for the force plot grid)
        force_samples = _pick_representative_samples(
            model, X_test, y_test, class_names, max_samples=6
        )
        results["force_plot_samples"] = force_samples

        if force_samples and is_multiclass:
            _plot_force_grid(
                explainer, shap_arr, X_test, y_test,
                force_samples, feature_names, class_names,
                model_name, save_dir,
            )

    return results


def _pick_representative_samples(model, X_test, y_test, class_names,
                                 max_samples=6):
    """Pick one correctly-classified sample per class (up to max_samples)."""
    predictions = model.predict(X_test)

    # Handle XGBoost integer predictions
    if hasattr(predictions[0], '__int__') and isinstance(predictions[0], (int, np.integer)):
        # predictions are integer-encoded, y_test might be strings
        # Skip matching for now, just pick diverse samples
        pass

    samples = []
    seen_classes = set()

    for i in range(len(y_test)):
        true_label = str(y_test[i])
        pred_label = str(predictions[i])

        if true_label == pred_label and true_label not in seen_classes:
            samples.append({
                "index": int(i),
                "true_class": true_label,
            })
            seen_classes.add(true_label)

        if len(samples) >= max_samples:
            break

    return samples


def _plot_force_grid(explainer, shap_values, X_test, y_test,
                     samples, feature_names, class_names,
                     model_name, save_dir):
    """Generate a grid showing per-sample SHAP waterfall for key predictions."""
    import matplotlib.pyplot as plt

    n = min(len(samples), 4)
    if n == 0:
        return

    fig, axes = plt.subplots(n, 1, figsize=(14, 4 * n))
    if n == 1:
        axes = [axes]

    for ax_idx, sample in enumerate(samples[:n]):
        idx = sample["index"]
        true_class = sample["true_class"]

        # Find which class index this corresponds to
        if true_class in class_names:
            class_idx = class_names.index(true_class)
        else:
            class_idx = 0

        # Get SHAP values for this sample and class
        # shap_values is 3D: either (samples, features, classes) or (classes, samples, features)
        n_feat = len(feature_names)
        if shap_values.ndim == 3:
            if shap_values.shape[1] == n_feat:
                # (n_samples, n_features, n_classes)
                sv = shap_values[idx, :, class_idx]
            else:
                # (n_classes, n_samples, n_features)
                sv = shap_values[class_idx, idx, :]
        else:
            sv = shap_values[idx]

        # Sort features by absolute SHAP value, show top 10
        top_k = 10
        sorted_feat_idx = np.argsort(np.abs(sv))[::-1][:top_k]

        feat_labels = [feature_names[i] for i in sorted_feat_idx]
        feat_shap = [sv[i] for i in sorted_feat_idx]
        feat_vals = [X_test[idx, i] for i in sorted_feat_idx]

        colors = ["#e74c3c" if v > 0 else "#3498db" for v in feat_shap]

        axes[ax_idx].barh(range(top_k), feat_shap[::-1], color=colors[::-1],
                          edgecolor="white", linewidth=0.5)
        axes[ax_idx].set_yticks(range(top_k))
        labels = [f"{feat_labels[i]} = {feat_vals[i]:.0f}"
                  for i in range(top_k)][::-1]
        axes[ax_idx].set_yticklabels(labels, fontsize=9)
        axes[ax_idx].set_title(f"Sample #{idx} — True: {true_class}",
                               fontsize=11, fontweight="bold")
        axes[ax_idx].axvline(x=0, color="gray", linewidth=0.5)
        axes[ax_idx].set_xlabel("SHAP value (impact on prediction)")

    plt.suptitle(
        f"Per-Sample Explanations — {model_name}\n"
        f"Red = pushes toward this class, Blue = pushes away",
        fontsize=13, fontweight="bold", y=1.02,
    )
    plt.tight_layout()

    path = os.path.join(
        save_dir, f"shap_force_{model_name.lower().replace(' ', '_')}.png"
    )
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[explain] Saved {os.path.basename(path)}")


if __name__ == "__main__":
    # Standalone: train models first, then run SHAP
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from ml.train import train_and_evaluate
    from data.load_soybean import load_soybean

    data = load_soybean()
    ml_results = train_and_evaluate(save_dir="results")

    # Re-train models to get fitted objects (train_and_evaluate returns metrics)
    # For standalone, we need the actual model objects
    from sklearn.ensemble import RandomForestClassifier
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200, random_state=42, n_jobs=-1
        ).fit(data["X_train"], data["y_train"]),
    }

    try:
        from xgboost import XGBClassifier
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        le.fit(data["class_names"])
        xgb = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            random_state=42, eval_metric="mlogloss", verbosity=0,
        )
        xgb.fit(data["X_train"], le.transform(data["y_train"]))
        models["XGBoost"] = xgb
    except ImportError:
        pass

    run_shap_analysis(
        models, data["X_train"], data["X_test"], data["y_test"],
        data["feature_names"], data["class_names"],
    )
