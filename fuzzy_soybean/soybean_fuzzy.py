"""
soybean_fuzzy.py

A hand-crafted fuzzy classification system for 6 soybean diseases,
using the same manual-inference approach as the eucalyptus system.

This deliberately covers only 6 of 15+ disease classes to demonstrate
the scalability limitation of fuzzy expert systems: writing rules for
every disease is impractical, while ML handles all classes effortlessly.

Covered diseases:
  1. brown-spot           (leaf symptom focus)
  2. frog-eye-leaf-spot   (leaf symptom focus)
  3. alternarialeaf-spot  (leaf symptom focus)
  4. brown-stem-rot       (stem symptom focus)
  5. charcoal-rot         (stem + root focus)
  6. downy-mildew         (leaf mildew focus)
"""

import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl


# ------------------------------------------------------------------ #
#  Disease labels
# ------------------------------------------------------------------ #
SOYBEAN_DISEASES = {
    "brown-spot":          "Brown Spot (Septoria glycines)",
    "frog-eye-leaf-spot":  "Frog-eye Leaf Spot (Cercospora sojina)",
    "alternarialeaf-spot": "Alternaria Leaf Spot",
    "brown-stem-rot":      "Brown Stem Rot",
    "charcoal-rot":        "Charcoal Rot (Macrophomina)",
    "downy-mildew":        "Downy Mildew",
}

COVERED_CLASSES = list(SOYBEAN_DISEASES.keys())


# ------------------------------------------------------------------ #
#  Fuzzy variables  (subset of soybean features)
# ------------------------------------------------------------------ #
# We only define variables for the features used in our rules.
# Each universe matches the integer encoding from the UCI dataset.

_vars = {}


def _make_var(name, max_val):
    """Create an Antecedent and store it."""
    v = ctrl.Antecedent(np.arange(0, max_val + 1, 1), name)
    _vars[name] = v
    return v


# Leaf-related
v_leaves        = _make_var("leaves", 1)         # 0=normal, 1=abnormal
v_leaf_halo     = _make_var("leafspots-halo", 2)  # 0=absent, 1=yellow, 2=no-yellow
v_leaf_marg     = _make_var("leafspots-marg", 1)  # 0=w-s-marg, 1=no-w-s-marg
v_leaf_size     = _make_var("leafspot-size", 1)    # 0=lt-1/8, 1=gt-1/8
v_leaf_mild     = _make_var("leaf-mild", 2)        # 0=absent, 1=upper, 2=lower

# Stem-related
v_stem          = _make_var("stem", 1)             # 0=normal, 1=abnormal
v_stem_cankers  = _make_var("stem-cankers", 3)     # 0=absent, 1=below, 2=above, 3=above-sec
v_int_discolor  = _make_var("int-discolor", 2)     # 0=none, 1=brown, 2=black
v_mycelium      = _make_var("mycelium", 1)         # 0=absent, 1=present
v_sclerotia     = _make_var("sclerotia", 1)        # 0=absent, 1=present

# Root-related
v_roots         = _make_var("roots", 2)            # 0=normal, 1=rotted, 2=galls

# Environmental
v_precip        = _make_var("precip", 2)           # 0=lt-norm, 1=norm, 2=gt-norm
v_temp          = _make_var("temp", 2)             # 0=lt-norm, 1=norm, 2=gt-norm

# Other
v_fruit_pods    = _make_var("fruit-pods", 3)       # 0=normal, 1=diseased, 2=few, 3=dna
v_ext_decay     = _make_var("external-decay", 2)   # 0=absent, 1=firm-dry, 2=watery
v_seed          = _make_var("seed", 1)             # 0=normal, 1=abnormal


# ------------------------------------------------------------------ #
#  Membership functions  (triangular, centered on each integer)
# ------------------------------------------------------------------ #
def _build_mfs():
    """Assign triangular MFs to every variable."""
    for var in _vars.values():
        for i in range(len(var.universe)):
            label = str(i)
            var[label] = fuzz.trimf(var.universe, [i - 0.5, i, i + 0.5])


_mfs_built = False


def _ensure_mfs():
    global _mfs_built
    if not _mfs_built:
        _build_mfs()
        _mfs_built = True


# ------------------------------------------------------------------ #
#  Rules  (same nested-tuple format as the eucalyptus system)
# ------------------------------------------------------------------ #
# Feature values are referenced by their integer encoding as strings.
# E.g., ("leaves", "1") means leaves=abnormal.

SOYBEAN_RULES = [
    # === Brown Spot ================================================
    # Large leaf spots with yellow halos on abnormal leaves
    {
        "antecedent": ("AND", ("leafspot-size", "1"), ("leafspots-halo", "1")),
        "consequent": "brown-spot",
        "description": "Large spots + yellow halos -> brown spot",
    },
    {
        "antecedent": ("AND", ("leaves", "1"), ("leafspot-size", "1"),
                       ("leafspots-marg", "1")),
        "consequent": "brown-spot",
        "description": "Abnormal leaves + large spots + no w-s margins -> brown spot",
    },
    {
        "antecedent": ("AND", ("precip", "2"), ("leafspot-size", "1"),
                       ("leaves", "1")),
        "consequent": "brown-spot",
        "description": "Above-normal rain + large leaf spots -> brown spot",
    },

    # === Frog-eye Leaf Spot ========================================
    # Small spots, no yellow halos (distinct eye-like pattern)
    {
        "antecedent": ("AND", ("leafspot-size", "0"), ("leafspots-halo", "2")),
        "consequent": "frog-eye-leaf-spot",
        "description": "Small spots + no yellow halos -> frog-eye leaf spot",
    },
    {
        "antecedent": ("AND", ("leafspot-size", "0"), ("leaves", "1"),
                       ("leafspots-marg", "1")),
        "consequent": "frog-eye-leaf-spot",
        "description": "Small spots + abnormal leaves + no w-s marg -> frog-eye",
    },

    # === Alternaria Leaf Spot ======================================
    # Water-soaked margins are key differentiator
    {
        "antecedent": ("AND", ("leafspots-marg", "0"), ("leafspot-size", "1")),
        "consequent": "alternarialeaf-spot",
        "description": "Water-soaked margins + large spots -> alternaria",
    },
    {
        "antecedent": ("AND", ("leafspots-marg", "0"), ("leaves", "1"),
                       ("leafspots-halo", "2")),
        "consequent": "alternarialeaf-spot",
        "description": "W-s margins + abnormal leaves + no-yellow halos -> alternaria",
    },

    # === Brown Stem Rot ============================================
    # Internal brown discoloration + abnormal stem, no external cankers
    {
        "antecedent": ("AND", ("int-discolor", "1"), ("stem", "1")),
        "consequent": "brown-stem-rot",
        "description": "Brown internal discoloration + abnormal stem -> brown stem rot",
    },
    {
        "antecedent": ("AND", ("int-discolor", "1"), ("stem-cankers", "0")),
        "consequent": "brown-stem-rot",
        "description": "Brown internal discoloration + no cankers -> brown stem rot",
    },
    {
        "antecedent": ("AND", ("int-discolor", "1"), ("external-decay", "1")),
        "consequent": "brown-stem-rot",
        "description": "Brown discoloration + firm/dry decay -> brown stem rot",
    },

    # === Charcoal Rot ==============================================
    # Mycelium/sclerotia present + rotted roots + abnormal stem
    {
        "antecedent": ("AND", ("mycelium", "1"), ("stem", "1")),
        "consequent": "charcoal-rot",
        "description": "Mycelium present + abnormal stem -> charcoal rot",
    },
    {
        "antecedent": ("AND", ("sclerotia", "1"), ("stem", "1")),
        "consequent": "charcoal-rot",
        "description": "Sclerotia present + abnormal stem -> charcoal rot",
    },
    {
        "antecedent": ("AND", ("roots", "1"), ("mycelium", "1")),
        "consequent": "charcoal-rot",
        "description": "Rotted roots + mycelium -> charcoal rot",
    },
    {
        "antecedent": ("AND", ("temp", "2"), ("mycelium", "1")),
        "consequent": "charcoal-rot",
        "description": "Above-normal temp + mycelium -> charcoal rot (heat-favored)",
    },

    # === Downy Mildew ==============================================
    # Leaf mildew present (upper or lower surface)
    {
        "antecedent": ("leaf-mild", "1"),
        "consequent": "downy-mildew",
        "description": "Mildew on upper leaf surface -> downy mildew",
    },
    {
        "antecedent": ("leaf-mild", "2"),
        "consequent": "downy-mildew",
        "description": "Mildew on lower leaf surface -> downy mildew",
    },
    {
        "antecedent": ("AND", ("leaves", "1"),
                       ("OR", ("leaf-mild", "1"), ("leaf-mild", "2"))),
        "consequent": "downy-mildew",
        "description": "Abnormal leaves + mildew on either surface -> downy mildew",
    },
    {
        "antecedent": ("AND", ("seed", "1"),
                       ("OR", ("leaf-mild", "1"), ("leaf-mild", "2"))),
        "consequent": "downy-mildew",
        "description": "Abnormal seed + leaf mildew -> downy mildew",
    },
]


# ------------------------------------------------------------------ #
#  Inference engine  (reuse same pattern as eucalyptus controller)
# ------------------------------------------------------------------ #

def _get_membership(var_name, term, value):
    """Membership degree of `value` in term `term` of variable `var_name`."""
    var = _vars[var_name]
    return float(fuzz.interp_membership(var.universe, var[term].mf, value))


def _evaluate_clause(clause, sample):
    """Recursively evaluate a fuzzy clause against a sample dict."""
    if clause[0] == "AND":
        return min(_evaluate_clause(c, sample) for c in clause[1:])
    elif clause[0] == "OR":
        return max(_evaluate_clause(c, sample) for c in clause[1:])
    else:
        var_name, term = clause
        value = sample.get(var_name, 0)
        return _get_membership(var_name, term, value)


def predict_one(sample: dict) -> dict:
    """
    Predict disease for a single sample.

    Parameters
    ----------
    sample : dict
        Feature name -> integer value (matching UCI encoding).

    Returns
    -------
    dict with 'scores', 'prediction', 'prediction_label', 'confidence'.
    """
    _ensure_mfs()

    scores = {d: 0.0 for d in COVERED_CLASSES}

    for rule in SOYBEAN_RULES:
        strength = _evaluate_clause(rule["antecedent"], sample)
        disease = rule["consequent"]
        scores[disease] = max(scores[disease], strength)

    max_score = max(scores.values())
    if max_score > 0:
        prediction = max(scores, key=scores.get)
    else:
        prediction = "unknown"

    return {
        "scores": scores,
        "prediction": prediction,
        "prediction_label": SOYBEAN_DISEASES.get(prediction, "Unknown / uncovered"),
        "confidence": round(max_score, 4),
    }


def predict_batch(df, feature_names):
    """
    Predict disease for every row in a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Rows are samples, columns are feature names.
    feature_names : list[str]
        Column names matching the variable names.

    Returns
    -------
    list[str]  –  predicted class for each sample.
    """
    _ensure_mfs()
    predictions = []

    for _, row in df.iterrows():
        sample = {col: int(row[col]) for col in feature_names if col in _vars}
        result = predict_one(sample)
        predictions.append(result["prediction"])

    return predictions
