"""
controller.py

Fuzzy inference engine for eucalyptus disease diagnosis.

Design
------
Instead of placing 10 unrelated diseases on a single continuous axis
and using centroid defuzzification (which makes no sense for categorical
outputs), this controller evaluates each rule's **firing strength**
and aggregates them per-disease class.

Pipeline:
  1. Fuzzify all crisp inputs  (membership degree via triangular MFs)
  2. Evaluate each rule's antecedent  (AND → min, OR → max)
  3. Group rules by disease and take the maximum firing strength
  4. The diagnosis is the disease with the highest confidence score
  5. If no rule fires at all → Healthy

This is a standard fuzzy classification approach and avoids the
meaningless interpolation between unrelated disease categories.
"""

import skfuzzy as fuzz

from .membership_functions import build_membership_functions
from .rules import RULES, DISEASE_LABELS
from .variables import (
    leaf_spot,
    leaf_coverage,
    terminal_shoot,
    fruiting_body,
    spore_presence,
    humidity,
    location,
    mycelium,
    canker,
    epicormic_shoots,
    stem_discoloration,
    fruiting_dead,
    microscopic,
    competition_stress,
    vegetation,
    site_microclimate,
    kino_pocket,
)


# ------------------------------------------------------------------ #
#  Map variable names → skfuzzy Antecedent objects
# ------------------------------------------------------------------ #
VARIABLES = {
    "leaf_spot": leaf_spot,
    "leaf_coverage": leaf_coverage,
    "terminal_shoot": terminal_shoot,
    "fruiting_body": fruiting_body,
    "spore_presence": spore_presence,
    "humidity": humidity,
    "location": location,
    "mycelium": mycelium,
    "canker": canker,
    "epicormic_shoots": epicormic_shoots,
    "stem_discoloration": stem_discoloration,
    "fruiting_dead": fruiting_dead,
    "microscopic": microscopic,
    "competition_stress": competition_stress,
    "vegetation": vegetation,
    "site_microclimate": site_microclimate,
    "kino_pocket": kino_pocket,
}


# ------------------------------------------------------------------ #
#  Default (safe/neutral) crisp values for every input
# ------------------------------------------------------------------ #
DEFAULT_INPUTS = {
    "leaf_spot": 0,              # none
    "leaf_coverage": 0,          # none
    "terminal_shoot": 2,         # healthy
    "fruiting_body": 0,          # none
    "spore_presence": 0,         # none
    "humidity": 0,               # low_dry
    "location": 6,               # unknown
    "mycelium": 0,               # none
    "canker": 0,                 # none  (was missing before — bug fix)
    "epicormic_shoots": 0,       # none
    "stem_discoloration": 0,     # none
    "fruiting_dead": 0,          # none
    "microscopic": 0,            # clamp_connections (rarely diagnostic)
    "competition_stress": 1,     # not_suppressed
    "vegetation": 0,             # none
    "site_microclimate": 3,      # plantation_edge (least humid)
    "kino_pocket": 0,            # absent
}


# ------------------------------------------------------------------ #
#  Internal helpers
# ------------------------------------------------------------------ #
_mfs_built = False


def _ensure_mfs():
    """Build membership functions once."""
    global _mfs_built
    if not _mfs_built:
        build_membership_functions()
        _mfs_built = True


def _get_membership(var_name: str, term_name: str, crisp_value: float) -> float:
    """Return the membership degree of *crisp_value* in *term_name*."""
    var = VARIABLES[var_name]
    return float(
        fuzz.interp_membership(var.universe, var[term_name].mf, crisp_value)
    )


def _evaluate_clause(clause: tuple, inputs: dict) -> float:
    """
    Recursively evaluate a fuzzy rule clause.

    Clause formats
    --------------
    Leaf  : ("var_name", "term_name")             → membership degree
    AND   : ("AND", clause1, clause2, ...)        → min of sub-clauses
    OR    : ("OR",  clause1, clause2, ...)        → max of sub-clauses
    """
    if clause[0] == "AND":
        return min(_evaluate_clause(c, inputs) for c in clause[1:])
    elif clause[0] == "OR":
        return max(_evaluate_clause(c, inputs) for c in clause[1:])
    else:
        var_name, term_name = clause
        return _get_membership(var_name, term_name, inputs[var_name])


# ------------------------------------------------------------------ #
#  Public API
# ------------------------------------------------------------------ #

def diagnose(inputs: dict) -> dict:
    """
    Run fuzzy diagnosis given a dict of crisp inputs.

    Parameters
    ----------
    inputs : dict
        Keys are variable names (e.g. ``"leaf_spot"``, ``"humidity"``).
        Values are crisp integers matching the variable universes.
        Missing variables are filled with safe defaults.

    Returns
    -------
    dict with the following keys:
        ``scores``          – {disease_key: confidence} for every disease
        ``diagnosis``       – key of the top-scoring disease (or "healthy")
        ``diagnosis_label`` – human-readable label for the diagnosis
        ``confidence``      – confidence score (0.0 – 1.0) of the top disease
        ``rules_fired``     – list of dicts for every rule that fired
    """
    _ensure_mfs()

    # Merge defaults with user-provided inputs
    all_inputs = {**DEFAULT_INPUTS, **inputs}

    # Evaluate every rule
    disease_scores: dict[str, float] = {}
    rules_fired: list[dict] = []

    for rule in RULES:
        strength = _evaluate_clause(rule["antecedent"], all_inputs)
        disease_key = rule["consequent"]

        if strength > 0:
            rules_fired.append({
                "description": rule["description"],
                "strength": round(strength, 4),
                "consequent": disease_key,
            })

        # Keep the MAX firing strength per disease
        disease_scores[disease_key] = max(
            disease_scores.get(disease_key, 0.0), strength
        )

    # Ensure every known disease appears in the scores dict
    for key in DISEASE_LABELS:
        disease_scores.setdefault(key, 0.0)

    # Determine the winner
    max_score = max(disease_scores.values())
    if max_score > 0:
        diagnosis = max(disease_scores, key=disease_scores.get)
        confidence = disease_scores[diagnosis]
    else:
        diagnosis = "healthy"
        confidence = 1.0

    return {
        "scores": disease_scores,
        "diagnosis": diagnosis,
        "diagnosis_label": DISEASE_LABELS.get(
            diagnosis, "Healthy — No significant disease detected"
        ),
        "confidence": round(confidence, 4),
        "rules_fired": sorted(
            rules_fired, key=lambda r: r["strength"], reverse=True
        ),
    }