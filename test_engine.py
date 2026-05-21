"""
test_engine.py

Smoke tests for the refactored fuzzy inference engine.
Run with:  pytest test_engine.py -v
"""

from fuzzy.controller import diagnose


def test_aulographina_dark_corky_spots():
    """Dark corky leaf spots should diagnose Aulographina eucalypti."""
    result = diagnose({
        "leaf_spot": 3,       # dark_corky
        "leaf_coverage": 2,   # partial
        "humidity": 2,        # frequent_rain
        "location": 6,        # unknown (neutral)
        "mycelium": 0,        # none
        "canker": 0,          # none
        "terminal_shoot": 2,  # healthy
    })
    assert result["diagnosis"] == "aulographina_eucalypti", (
        f"Expected aulographina_eucalypti, got {result['diagnosis']}"
    )
    assert result["confidence"] > 0, "Confidence should be > 0"
    assert any(r["consequent"] == "aulographina_eucalypti" for r in result["rules_fired"]), (
        "At least one Aulographina rule should have fired"
    )


def test_pink_disease_pustules_on_stem():
    """Pink pustules on stem with canker should diagnose Pink disease."""
    result = diagnose({
        "leaf_spot": 0,       # none
        "leaf_coverage": 0,   # none
        "humidity": 1,        # high_humidity
        "location": 4,        # stem_branch_surface
        "mycelium": 2,        # pink_pustules
        "canker": 1,          # elongated_diffuse
        "terminal_shoot": 1,  # blighted
    })
    assert result["diagnosis"] == "pink_disease", (
        f"Expected pink_disease, got {result['diagnosis']}"
    )
    assert result["confidence"] > 0
    assert len(result["rules_fired"]) >= 3, (
        f"Expected at least 3 rules to fire for classic pink disease, got {len(result['rules_fired'])}"
    )


def test_healthy_no_symptoms():
    """All healthy/none inputs should diagnose healthy with no rules fired."""
    result = diagnose({
        "leaf_spot": 0,
        "leaf_coverage": 0,
        "humidity": 0,
        "location": 6,
        "mycelium": 0,
        "canker": 0,
        "terminal_shoot": 2,
    })
    assert result["diagnosis"] == "healthy", (
        f"Expected healthy, got {result['diagnosis']}"
    )
    assert result["confidence"] == 1.0, (
        f"Healthy diagnosis should have confidence 1.0, got {result['confidence']}"
    )
    assert len(result["rules_fired"]) == 0, (
        f"No rules should fire for a healthy tree, got {len(result['rules_fired'])}"
    )


def test_cylindrocladium_leaf_blight():
    """Chocolate-grey irregular spots covering much of leaf should diagnose Cylindrocladium."""
    result = diagnose({
        "leaf_spot": 1,       # choc_grey_irregular
        "leaf_coverage": 3,   # much_of_leaf
        "humidity": 1,        # high_humidity
        "location": 6,        # unknown
        "mycelium": 0,
        "canker": 0,
        "terminal_shoot": 2,
    })
    assert result["diagnosis"] == "cylindro_leaf_blight", (
        f"Expected cylindro_leaf_blight, got {result['diagnosis']}"
    )
    assert result["confidence"] > 0


def test_microsphaeropsis_purple_margin():
    """Large brown lesion with purple margins should diagnose Microsphaeropsis."""
    result = diagnose({
        "leaf_spot": 5,       # large_brown_purple_margin
        "leaf_coverage": 2,   # partial
        "humidity": 0,        # low_dry
        "location": 6,        # unknown
        "mycelium": 0,
        "canker": 0,
        "terminal_shoot": 2,
    })
    assert result["diagnosis"] == "microsphaeropsis_globulosa", (
        f"Expected microsphaeropsis_globulosa, got {result['diagnosis']}"
    )
    assert result["confidence"] > 0


def test_scores_dict_contains_all_diseases():
    """The scores dict should always contain entries for every known disease."""
    result = diagnose({"leaf_spot": 0})
    from fuzzy.rules import DISEASE_LABELS
    for disease_key in DISEASE_LABELS:
        assert disease_key in result["scores"], (
            f"Disease '{disease_key}' missing from scores dict"
        )


def test_coniothyrium_canker_suppressed_tree():
    """Severely suppressed tree with sunken canker on young tops → Coniothyrium."""
    result = diagnose({
        "competition_stress": 0,  # severely_suppressed
        "canker": 2,              # discrete_sunken
        "location": 3,            # young_tops
        "leaf_spot": 0,
        "mycelium": 0,
        "terminal_shoot": 2,
    })
    assert result["diagnosis"] == "coniothyrium_canker", (
        f"Expected coniothyrium_canker, got {result['diagnosis']}"
    )
    assert result["confidence"] > 0


if __name__ == "__main__":
    import sys
    tests = [
        test_aulographina_dark_corky_spots,
        test_pink_disease_pustules_on_stem,
        test_healthy_no_symptoms,
        test_cylindrocladium_leaf_blight,
        test_microsphaeropsis_purple_margin,
        test_scores_dict_contains_all_diseases,
        test_coniothyrium_canker_suppressed_tree,
    ]
    failed = 0
    for test_fn in tests:
        name = test_fn.__name__
        try:
            test_fn()
            print(f"  PASS  {name}")
        except AssertionError as e:
            print(f"  FAIL  {name}: {e}")
            failed += 1

    print(f"\n{len(tests) - failed}/{len(tests)} tests passed.")
    sys.exit(1 if failed else 0)
