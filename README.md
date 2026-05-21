# Plant Disease Diagnosis — Fuzzy Logic vs Machine Learning

**Can a hand-crafted fuzzy expert system match modern ML for plant disease classification?**

I built both approaches and compared them head-to-head on the same real-world dataset to find out.

## Key Findings

| Approach | Accuracy | Macro F1 | Classes | Training Data |
|----------|----------|----------|---------|---------------|
| **XGBoost** | **91.8%** | **94.8%** | 17/17 | 302 samples |
| Random Forest | 90.2% | 94.1% | 17/17 | 302 samples |
| KNN | 80.3% | 75.2% | 17/17 | 302 samples |
| Fuzzy Logic | 46.9% | 45.1% | 6/17 | **0 samples** |

**ML wins on accuracy. Fuzzy wins on interpretability and zero-data operation.**

### Per-Disease Breakdown

The fuzzy system **ties ML at 100%** on brown-spot and charcoal-rot (diseases with distinctive symptoms), but scores **0%** on downy-mildew and frog-eye-leaf-spot — diseases requiring subtle multi-feature patterns the hand-crafted rules don't capture.

| Disease | XGBoost | Fuzzy | Winner |
|---------|---------|-------|--------|
| brown-spot | 100% | 100% | Tie |
| charcoal-rot | 100% | 100% | Tie |
| brown-stem-rot | 100% | 75% | ML |
| alternarialeaf-spot | 62.5% | 25% | ML |
| frog-eye-leaf-spot | 87.5% | 0% | ML |
| downy-mildew | 100% | 0% | ML |

### Feature Overlap: Do Experts Pick the Right Features?

The fuzzy rules reference 15 of 35 available features. Of ML's top 10 most important features, **4 are also used in fuzzy rules** (leafspot-size, stem-cankers, leafspots-halo, precip). However, ML's top features include `date`, `canker-lesion`, and `area-damaged` — which no fuzzy rule touches. Expert intuition partially validates, but has blind spots.

---

## The Investigation

### The Question

In domains like agriculture and medicine, we often face a choice:
- **Machine Learning**: high accuracy, but requires labeled data and acts as a black box
- **Fuzzy Expert Systems**: fully explainable, works with zero training data, but requires manual rule engineering and scales poorly

I wanted to quantify this trade-off using a real plant disease classification problem.

### The Dataset

**UCI Soybean (Large)** — 302 samples, 35 categorical symptom features, 17 disease classes.

Features include: `stem-cankers`, `mycelium`, `fruiting-bodies`, `leaf-spots`, `canker-lesion`, `precipitation`, `temperature` — real observable plant symptoms. Perfect for comparing rule-based vs data-driven approaches.

### The Approaches

**ML Pipeline** (`ml/train.py`):
- Random Forest, XGBoost, KNN
- 5-fold stratified cross-validation
- Full evaluation: accuracy, macro-F1, confusion matrices, feature importance
- SHAP explainability analysis for post-hoc interpretability (`ml/explain.py`)

**Fuzzy Expert System** (`fuzzy_soybean/soybean_fuzzy.py`):
- 18 hand-crafted rules based on plant pathology knowledge
- Covers 6 of 17 diseases (brown spot, frog-eye, alternaria, brown stem rot, charcoal rot, downy mildew)
- Manual inference engine: fuzzification → rule evaluation (AND=min, OR=max) → max firing strength per disease
- Evaluated on the **same test set** as ML models

### SHAP: Can ML Be Made Interpretable Too?

The fuzzy system's main selling point is interpretability. But **SHAP (SHapley Additive exPlanations)** demonstrates that ML models *can* also be made interpretable — at extra engineering cost. This somewhat undercuts the fuzzy system's advantage, making the real trade-off less about interpretability and more about **effort** and **data availability**.

---

## Project Structure

```
project/
├── fuzzy/                          # Eucalyptus fuzzy expert system
│   ├── variables.py                #   17 input variables
│   ├── membership_functions.py     #   Triangular MFs
│   ├── rules.py                    #   25 rules + disease labels
│   └── controller.py               #   Manual inference engine
│
├── fuzzy_soybean/                  # Soybean fuzzy system (for comparison)
│   └── soybean_fuzzy.py            #   18 rules, 6 diseases
│
├── ml/                             # ML pipeline
│   ├── train.py                    #   RF, XGBoost, KNN training + eval
│   └── explain.py                  #   SHAP explainability analysis
│
├── data/                           # Dataset handling
│   └── load_soybean.py             #   UCI Soybean loader + preprocessing
│
├── results/                        # Generated outputs
│   ├── comparison.png              #   ML vs Fuzzy accuracy chart
│   ├── per_class_comparison.png    #   Per-disease accuracy breakdown
│   ├── feature_overlap.png         #   Feature overlap visualization
│   ├── shap_bar_*.png              #   SHAP feature importance
│   ├── shap_summary_*.png          #   SHAP summary plots
│   ├── shap_force_*.png            #   Per-sample SHAP explanations
│   ├── confusion_matrix_*.png      #   Per-model confusion matrices
│   ├── feature_importance_*.png    #   sklearn feature importance
│   ├── comparison.json             #   Full comparison data
│   └── ml_results.json             #   ML metrics
│
├── compare.py                      # Head-to-head comparison script
├── app.py                          # Streamlit app (3 tabs)
├── main.py                         # CLI eucalyptus diagnosis
├── test_engine.py                  # 7 tests with assertions (pytest)
├── requirements.txt                # Pinned dependencies
└── README.md                       # This file
```

---

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Run the comparison

```bash
python compare.py
```

This trains all ML models, runs SHAP analysis, evaluates the fuzzy system, and generates all charts in `results/`.

### Launch the app

```bash
streamlit run app.py
```

Three tabs:
1. **Eucalyptus Diagnosis** — interactive fuzzy expert system with preset demo inputs
2. **ML vs Fuzzy Comparison** — metrics, SHAP plots, per-class breakdown, feature overlap
3. **How It Works** — architecture explanation and the centroid defuzzification fix

### Run tests

```bash
pytest test_engine.py -v
```

---

## The Eucalyptus Fuzzy System

A fully-functional fuzzy expert system for diagnosing 10 eucalyptus tree diseases using 25 rules and 17 symptom variables.

**How it works:**
1. User describes symptoms (leaf spots, canker type, mycelium, humidity, etc.)
2. Each input is fuzzified using triangular membership functions
3. 25 expert rules are evaluated (AND = min, OR = max)
4. Rules are grouped by disease — each gets an independent confidence score
5. Diagnosis = disease with the highest confidence

**Key design choice:** Diseases are scored independently (not placed on a single numerical axis). This avoids the classic fuzzy classification mistake of averaging between unrelated categories via centroid defuzzification.

---

## What I Learned

1. **ML is strictly better for accuracy** when you have labeled data. XGBoost hit 91.8% with minimal tuning.
2. **Fuzzy logic doesn't scale.** Writing 18 rules for 6 diseases took significant effort. Scaling to 17 diseases would be impractical.
3. **Explainability has real value.** In agriculture/medicine, "the model says charcoal rot because mycelium is present and the stem is abnormal" is far more useful than "the model says charcoal rot (p=0.87)."
4. **ML CAN be made interpretable** — SHAP provides per-feature, per-prediction explanations — but at extra engineering cost.
5. **Expert intuition partially validates.** 4 of ML's top 10 features match fuzzy rule features. But experts miss important features like `date` and `area-damaged`.
6. **The two approaches aren't competitors — they're complements.** Use ML for accurate triage, use fuzzy rules for explainable second-opinion.

---

## Limitations

- The fuzzy system was intentionally limited to 6/17 classes to demonstrate the scalability problem. With more time and domain expertise, accuracy would improve.
- The ML models use default/minimal hyperparameter tuning. Performance could be higher with systematic optimization.
- The UCI Soybean dataset is small (302 samples). Results may not generalize to larger, noisier real-world datasets.
- The fuzzy-to-ML comparison is inherently asymmetric: ML sees all training data, fuzzy sees none. This is by design (it's the point), but it means the accuracy gap is expected.

---

## Tech Stack

- **Python 3.11+**
- **scikit-fuzzy** — membership functions and fuzzy math
- **scikit-learn** — Random Forest, KNN, evaluation metrics
- **XGBoost** — gradient boosting classifier
- **SHAP** — model explainability
- **Streamlit** — interactive web UI
- **matplotlib + seaborn** — visualization
- **pandas + numpy** — data handling
