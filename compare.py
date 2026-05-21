"""
compare.py

Head-to-head comparison: ML classifiers vs hand-crafted fuzzy system
on the UCI Soybean (Large) dataset.

Outputs:
  - Printed comparison table
  - Per-class accuracy breakdown (ML vs fuzzy on each disease)
  - Feature overlap analysis (ML importance vs fuzzy rule features)
  - SHAP explainability analysis
  - Saved comparison chart  (results/comparison.png)
  - Saved summary JSON      (results/comparison.json)

Usage:
    python compare.py
"""

import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data.load_soybean import load_soybean
from ml.train import train_and_evaluate
from ml.explain import run_shap_analysis
from fuzzy_soybean.soybean_fuzzy import (
    predict_batch,
    predict_one,
    COVERED_CLASSES,
    SOYBEAN_DISEASES,
    SOYBEAN_RULES,
    _vars,
)
from sklearn.metrics import accuracy_score, f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


# ------------------------------------------------------------------ #
#  Feature overlap: which features do fuzzy rules actually reference?
# ------------------------------------------------------------------ #
def _extract_fuzzy_features(rules):
    """Extract all feature names referenced by any fuzzy rule."""
    features = set()

    def _walk(clause):
        if clause[0] in ("AND", "OR"):
            for c in clause[1:]:
                _walk(c)
        else:
            features.add(clause[0])

    for rule in rules:
        _walk(rule["antecedent"])
    return sorted(features)


def _analyze_feature_overlap(ml_importance, fuzzy_features, top_n=10):
    """
    Compare ML feature importance ranking with fuzzy rule features.

    Returns a dict with overlap statistics.
    """
    # Sort ML features by importance
    sorted_ml = sorted(ml_importance.items(), key=lambda x: x[1], reverse=True)
    top_ml = [f[0] for f in sorted_ml[:top_n]]
    all_ml_ranked = [f[0] for f in sorted_ml]

    overlap_in_top = [f for f in top_ml if f in fuzzy_features]
    fuzzy_not_in_top = [f for f in fuzzy_features if f not in top_ml]
    top_ml_not_in_fuzzy = [f for f in top_ml if f not in fuzzy_features]

    # Where do fuzzy features rank in ML importance?
    fuzzy_ranks = {}
    for f in fuzzy_features:
        if f in all_ml_ranked:
            fuzzy_ranks[f] = all_ml_ranked.index(f) + 1  # 1-indexed
        else:
            fuzzy_ranks[f] = None

    return {
        "top_n": top_n,
        "top_ml_features": top_ml,
        "fuzzy_rule_features": fuzzy_features,
        "overlap_count": len(overlap_in_top),
        "overlap_features": overlap_in_top,
        "fuzzy_only": fuzzy_not_in_top,
        "ml_only_in_top": top_ml_not_in_fuzzy,
        "fuzzy_feature_ml_ranks": fuzzy_ranks,
    }


def _per_class_comparison(y_test, ml_preds, fuzzy_preds, covered_classes):
    """
    Per-class accuracy for ML vs fuzzy on the covered disease classes.
    """
    results = {}
    for cls in covered_classes:
        mask = y_test == cls
        n_samples = int(mask.sum())
        if n_samples == 0:
            continue

        ml_acc = float(accuracy_score(y_test[mask], ml_preds[mask]))
        fuzzy_acc = float(accuracy_score(
            y_test[mask], [fuzzy_preds[i] for i in range(len(fuzzy_preds)) if mask[i]]
        ))
        results[cls] = {
            "n_samples": n_samples,
            "ml_accuracy": round(ml_acc, 4),
            "fuzzy_accuracy": round(fuzzy_acc, 4),
            "ml_wins": ml_acc > fuzzy_acc,
        }

    return results


def run_comparison(save_dir="results"):
    """Run the full comparison pipeline."""
    os.makedirs(save_dir, exist_ok=True)

    # ---- 1. Load data ONCE ----
    print("\n" + "=" * 60)
    print("  LOADING DATASET")
    print("=" * 60)
    data = load_soybean()
    df_test = data["df_test"]
    y_test = data["y_test"]
    feature_names = data["feature_names"]
    class_names = data["class_names"]

    # ---- 2. Train ML models ----
    print("\n" + "=" * 60)
    print("  PHASE 1: Training ML Models")
    print("=" * 60)
    ml_results = train_and_evaluate(save_dir=save_dir, data=data)

    # ---- 3. Fuzzy predictions ----
    print("\n" + "=" * 60)
    print("  PHASE 2: Evaluating Fuzzy System")
    print("=" * 60)
    fuzzy_preds = predict_batch(df_test, feature_names)

    # ---- 4. Core fuzzy metrics ----
    fuzzy_acc_all = accuracy_score(y_test, fuzzy_preds)
    fuzzy_f1_all = f1_score(y_test, fuzzy_preds, average="macro", zero_division=0)

    covered_mask = np.isin(y_test, COVERED_CLASSES)
    if covered_mask.sum() > 0:
        y_covered = y_test[covered_mask]
        preds_covered = [fuzzy_preds[i] for i in range(len(fuzzy_preds)) if covered_mask[i]]
        fuzzy_acc_covered = accuracy_score(y_covered, preds_covered)
        fuzzy_f1_covered = f1_score(y_covered, preds_covered, average="macro",
                                     zero_division=0)
        n_covered = covered_mask.sum()
    else:
        fuzzy_acc_covered = 0.0
        fuzzy_f1_covered = 0.0
        n_covered = 0

    print(f"\n  Fuzzy System Results:")
    print(f"  All classes ({len(y_test)} samples):")
    print(f"    Accuracy : {fuzzy_acc_all:.1%}")
    print(f"    Macro F1 : {fuzzy_f1_all:.1%}")
    print(f"  Covered classes only ({n_covered} samples, {len(COVERED_CLASSES)} diseases):")
    print(f"    Accuracy : {fuzzy_acc_covered:.1%}")
    print(f"    Macro F1 : {fuzzy_f1_covered:.1%}")

    # ---- 5. Per-class breakdown ----
    print("\n" + "=" * 60)
    print("  PHASE 3: Per-Class Comparison")
    print("=" * 60)

    # Get the best ML model's predictions for per-class comparison
    best_ml_name = max(ml_results, key=lambda n: ml_results[n]["accuracy"])
    best_ml_model = ml_results[best_ml_name]["model"]

    ml_pred_raw = best_ml_model.predict(data["X_test"])

    # Handle XGBoost integer encoding
    if best_ml_name == "XGBoost":
        le = LabelEncoder()
        le.fit(class_names)
        ml_pred_labels = le.inverse_transform(ml_pred_raw)
    else:
        ml_pred_labels = ml_pred_raw

    per_class = _per_class_comparison(
        y_test, np.array(ml_pred_labels), fuzzy_preds, COVERED_CLASSES
    )

    print(f"\n  Per-class accuracy ({best_ml_name} vs Fuzzy):")
    print(f"  {'Disease':<25s} {'ML':>8s} {'Fuzzy':>8s} {'Winner':>8s}")
    print("  " + "-" * 51)
    for cls, res in sorted(per_class.items()):
        winner = best_ml_name if res["ml_wins"] else "Fuzzy" if res["ml_accuracy"] < res["fuzzy_accuracy"] else "Tie"
        print(f"  {cls:<25s} {res['ml_accuracy']:>7.1%} {res['fuzzy_accuracy']:>7.1%} {winner:>8s}")

    # ---- 6. Feature overlap analysis ----
    print("\n" + "=" * 60)
    print("  PHASE 4: Feature Overlap Analysis")
    print("=" * 60)

    fuzzy_features = _extract_fuzzy_features(SOYBEAN_RULES)

    # Use RF feature importance for overlap (most interpretable)
    rf_name = "Random Forest"
    if rf_name in ml_results and ml_results[rf_name]["feature_importance"]:
        overlap = _analyze_feature_overlap(
            ml_results[rf_name]["feature_importance"], fuzzy_features
        )
        print(f"\n  Fuzzy rules reference {len(fuzzy_features)} features: {fuzzy_features}")
        print(f"  ML top-10 features: {overlap['top_ml_features']}")
        print(f"  Overlap: {overlap['overlap_count']}/10 of ML's top features are in fuzzy rules")
        print(f"  Fuzzy features NOT in ML top-10: {overlap['fuzzy_only']}")
        print(f"  ML top-10 NOT in fuzzy rules: {overlap['ml_only_in_top']}")
        print(f"\n  Where fuzzy features rank in ML importance:")
        for feat, rank in sorted(overlap["fuzzy_feature_ml_ranks"].items(),
                                  key=lambda x: x[1] or 999):
            print(f"    {feat:<20s} -> ML rank #{rank}")
    else:
        overlap = None

    # ---- 7. SHAP analysis ----
    print("\n" + "=" * 60)
    print("  PHASE 5: SHAP Explainability Analysis")
    print("=" * 60)

    # Build model dict for SHAP (need fitted model objects)
    shap_models = {}
    for name, res in ml_results.items():
        if "model" in res:
            shap_models[name] = res["model"]

    shap_results = run_shap_analysis(
        shap_models, data["X_train"], data["X_test"], data["y_test"],
        feature_names, class_names, save_dir=save_dir,
    )

    # ---- 8. Print final comparison table ----
    print("\n" + "=" * 60)
    print("  FINAL COMPARISON")
    print("=" * 60)

    header = f"{'Model':<25s} {'Accuracy':>10s} {'Macro F1':>10s} {'Classes':>10s} {'Data Needed':>12s}"
    print(header)
    print("-" * len(header))

    n_classes = len(class_names)
    for name, res in ml_results.items():
        print(f"{name:<25s} {res['accuracy']:>9.1%} {res['macro_f1']:>9.1%} "
              f"{'all':>10s} {'yes':>12s}")

    print(f"{'Fuzzy (all classes)':<25s} {fuzzy_acc_all:>9.1%} {fuzzy_f1_all:>9.1%} "
          f"{f'{len(COVERED_CLASSES)}/{n_classes}':>10s} {'no':>12s}")
    print(f"{'Fuzzy (covered only)':<25s} {fuzzy_acc_covered:>9.1%} {fuzzy_f1_covered:>9.1%} "
          f"{f'{len(COVERED_CLASSES)}/{len(COVERED_CLASSES)}':>10s} {'no':>12s}")

    print("\n  Key Insight:")
    print("  ML models achieve higher accuracy across ALL classes with just data.")
    print("  Fuzzy system requires NO training data — only expert knowledge —")
    print("  but scales poorly and can't cover all diseases.")
    if overlap:
        print(f"  Feature overlap: {overlap['overlap_count']}/10 of ML's top features")
        print(f"  are also used in the fuzzy rules — expert intuition partially validated.")
    print("  Trade-off: accuracy vs interpretability vs data requirements.")

    # ---- 9. Save comparison JSON ----
    comparison = {
        "ml_models": {
            name: {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]}
            for name, r in ml_results.items()
        },
        "fuzzy_system": {
            "accuracy_all_classes": round(fuzzy_acc_all, 4),
            "macro_f1_all_classes": round(fuzzy_f1_all, 4),
            "accuracy_covered_only": round(fuzzy_acc_covered, 4),
            "macro_f1_covered_only": round(fuzzy_f1_covered, 4),
            "classes_covered": len(COVERED_CLASSES),
            "total_classes": n_classes,
        },
        "per_class_comparison": per_class,
        "feature_overlap": overlap,
        "shap_available": shap_results is not None,
        "shap_importance": (
            shap_results["mean_shap_importance"] if shap_results else None
        ),
        "insight": (
            "ML wins on accuracy and coverage. "
            "Fuzzy wins on interpretability and zero-data requirement."
        ),
    }

    comp_path = os.path.join(save_dir, "comparison.json")
    with open(comp_path, "w") as f:
        json.dump(comparison, f, indent=2)
    print(f"\n[compare] Saved to {comp_path}")

    # ---- 10. Charts ----
    _plot_comparison(ml_results, fuzzy_acc_all, fuzzy_acc_covered,
                     fuzzy_f1_all, fuzzy_f1_covered, save_dir)
    _plot_per_class(per_class, best_ml_name, save_dir)
    if overlap:
        _plot_feature_overlap(overlap, ml_results[rf_name]["feature_importance"],
                              save_dir)

    return comparison


# ------------------------------------------------------------------ #
#  Plotting helpers
# ------------------------------------------------------------------ #

def _plot_comparison(ml_results, fuzzy_acc_all, fuzzy_acc_cov,
                     fuzzy_f1_all, fuzzy_f1_cov, save_dir):
    """Generate the side-by-side comparison chart."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[compare] matplotlib not installed, skipping chart.")
        return

    names = list(ml_results.keys()) + ["Fuzzy\n(all)", "Fuzzy\n(covered)"]
    accs = [ml_results[n]["accuracy"] * 100 for n in ml_results]
    accs += [fuzzy_acc_all * 100, fuzzy_acc_cov * 100]

    f1s = [ml_results[n]["macro_f1"] * 100 for n in ml_results]
    f1s += [fuzzy_f1_all * 100, fuzzy_f1_cov * 100]

    colors = ["#4CAF50"] * len(ml_results) + ["#FF5722", "#FF9800"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Accuracy
    bars = ax1.bar(names, accs, color=colors, edgecolor="white", linewidth=0.5)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Accuracy: ML vs Fuzzy")
    ax1.set_ylim(0, 105)
    for bar, val in zip(bars, accs):
        ax1.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", fontsize=9)

    # F1
    bars = ax2.bar(names, f1s, color=colors, edgecolor="white", linewidth=0.5)
    ax2.set_ylabel("Macro F1 (%)")
    ax2.set_title("Macro F1: ML vs Fuzzy")
    ax2.set_ylim(0, 105)
    for bar, val in zip(bars, f1s):
        ax2.annotate(f"{val:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, val),
                     xytext=(0, 3), textcoords="offset points",
                     ha="center", fontsize=9)

    plt.suptitle("Plant Disease Classification: ML vs Fuzzy Logic", fontsize=13,
                 fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("[compare] Saved comparison.png")


def _plot_per_class(per_class, ml_name, save_dir):
    """Plot per-class accuracy comparison between ML and fuzzy."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return

    diseases = sorted(per_class.keys())
    ml_accs = [per_class[d]["ml_accuracy"] * 100 for d in diseases]
    fuzzy_accs = [per_class[d]["fuzzy_accuracy"] * 100 for d in diseases]

    x = np.arange(len(diseases))
    width = 0.35

    fig, ax = plt.subplots(figsize=(12, 6))
    bars1 = ax.bar(x - width / 2, ml_accs, width, label=ml_name,
                   color="#4CAF50", edgecolor="white", linewidth=0.5)
    bars2 = ax.bar(x + width / 2, fuzzy_accs, width, label="Fuzzy System",
                   color="#FF9800", edgecolor="white", linewidth=0.5)

    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"Per-Disease Accuracy: {ml_name} vs Fuzzy (Covered Classes Only)")
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace("-", "-\n") for d in diseases],
                       fontsize=9, ha="center")
    ax.set_ylim(0, 115)
    ax.legend()

    for bars in [bars1, bars2]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.0f}%",
                        xy=(bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "per_class_comparison.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("[compare] Saved per_class_comparison.png")


def _plot_feature_overlap(overlap, ml_importance, save_dir):
    """Visualize which features are used by fuzzy rules vs ML importance."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        return

    # Show top 15 ML features, highlight those also used in fuzzy rules
    sorted_ml = sorted(ml_importance.items(), key=lambda x: x[1], reverse=True)[:15]
    features = [f[0] for f in sorted_ml]
    importances = [f[1] for f in sorted_ml]
    fuzzy_set = set(overlap["fuzzy_rule_features"])

    colors = ["#6C5CE7" if f in fuzzy_set else "#BDC3C7" for f in features]

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(range(len(features)), importances[::-1], color=colors[::-1],
            edgecolor="white", linewidth=0.5)
    ax.set_yticks(range(len(features)))

    labels = []
    for f in features[::-1]:
        label = f
        if f in fuzzy_set:
            label += " ✦"
        labels.append(label)
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel("Random Forest Feature Importance")
    ax.set_title("Feature Importance: ML vs Fuzzy Rule Coverage\n"
                 "Purple ✦ = also used in fuzzy rules, Grey = ML only")

    # Legend
    legend_elements = [
        mpatches.Patch(facecolor="#6C5CE7", label="Used in both ML & fuzzy rules"),
        mpatches.Patch(facecolor="#BDC3C7", label="ML only (no fuzzy rule)"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "feature_overlap.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print("[compare] Saved feature_overlap.png")


if __name__ == "__main__":
    run_comparison()
