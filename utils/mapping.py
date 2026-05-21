"""
mapping.py

Helper functions that map user-friendly option strings
to the numeric indices used in the fuzzy universes.

Each function returns an integer that should match the centers
of the membership functions defined in fuzzy/membership_functions.py.
"""


# ---------- LEAF SPOT APPEARANCE ----------

def map_leaf_spot(label: str) -> int:
    """
    Map leaf spot description label to index (0..6).
    Labels must match the options used in visuals.print_menu().
    """
    mapping = {
        "none": 0,
        "choc_grey_irregular": 1,
        "grey_water_soaked": 2,
        "dark_corky": 3,
        "med_large_reddish_brown": 4,
        "large_brown_purple_margin": 5,
        "vary_shape_color_both_sides": 6,
    }
    return mapping[label]


# ---------- LEAF COVERAGE BY LESIONS ----------

def map_leaf_coverage(label: str) -> int:
    """
    Map leaf coverage label to index (0..4).
    """
    mapping = {
        "none": 0,
        "margin_only": 1,
        "partial": 2,
        "much_of_leaf": 3,
        "entire_leaf": 4,
    }
    return mapping[label]


# ---------- HUMIDITY / RAINFALL ----------

def map_humidity(label: str) -> int:
    """
    Map humidity/rainfall condition to index (0..2).
    """
    mapping = {
        "low_dry": 0,
        "high_humidity": 1,
        "frequent_rain": 2,
    }
    return mapping[label]


# ---------- INFECTION LOCATION ON TREE ----------

def map_location(label: str) -> int:
    mapping = {
        "lower_crowns": 0,
        "coppice_shoots": 1,
        "young_leaves": 2,
        "young_tops": 3,
        "stem_branch_surface": 4,
        "underside_dead_branches": 5,
        "unknown": 6,
    }
    return mapping[label]


# ---------- MYCELIUM APPEARANCE ----------

def map_mycelium(label: str) -> int:
    mapping = {
        "none": 0,
        "cobweb_white": 1,
        "pink_pustules": 2,
        "salmon_crust": 3,
        "orange_red": 4,
    }
    return mapping[label]


# ---------- CANKER TYPE ----------

def map_canker(label: str) -> int:
    """
    Map canker type to index (0..4).
    BUG FIX: "none" re-added so users can indicate no canker observed.
    """
    mapping = {
        "none": 0,
        "elongated_diffuse": 1,
        "discrete_sunken": 2,
        "large_necrotic": 3,
        "basal": 4,
    }
    return mapping[label]


# ---------- EPICORMIC SHOOTS ----------

def map_epicormic_shoots(label: str) -> int:
    mapping = {
        "none": 0,
        "clusters": 1,
    }
    return mapping[label]


# ---------- TERMINAL SHOOT CONDITION ----------

def map_terminal_shoot(label: str) -> int:
    mapping = {
        "totally_defoliated": 0,
        "blighted": 1,
        "healthy": 2,
    }
    return mapping[label]


# ---------- SPORE PRESENCE ----------

def map_spore_presence(label: str) -> int:
    mapping = {
        "none": 0,
        "white_spores_margin": 1,
        "white_spores_necrotic": 2,
    }
    return mapping[label]


# ---------- FRUITING BODY MORPHOLOGY ----------

def map_fruiting_body(label: str) -> int:
    mapping = {
        "none": 0,
        "cup_shaped": 1,
        "moist": 2,
        "pigmented_margins": 3,
        "creamy_macroconidia": 4,
    }
    return mapping[label]


# ---------- STEM DISCOLORATION ----------

def map_stem_discoloration(label: str) -> int:
    mapping = {
        "none": 0,
        "red_brown_kino": 1,
    }
    return mapping[label]


# ---------- FRUITING ON DEAD TISSUE ----------

def map_fruiting_dead(label: str) -> int:
    mapping = {
        "none": 0,
        "perithecia_pycnidia": 1,
        "globose_necks": 2,
    }
    return mapping[label]


# ---------- MICROSCOPIC STRUCTURES ----------

def map_microscopic(label: str) -> int:
    mapping = {
        "clamp_connections": 0,
        "basidia_basidiospores": 1,
        "conidiogenous_conidia": 2,
        "pigmented_chlamydospores": 3,
        "swollen_hyphal_cells": 4,
        "septate_ascospores": 5,
    }
    return mapping[label]


# ---------- COMPETITION / STRESS ----------

def map_competition_stress(label: str) -> int:
    mapping = {
        "severely_suppressed": 0,
        "not_suppressed": 1,
    }
    return mapping[label]


# ---------- SURROUNDING VEGETATION ----------

def map_vegetation(label: str) -> int:
    mapping = {
        "none": 0,
        "rubber_acacia_citrus_coffee_cacao": 1,
    }
    return mapping[label]


# ---------- SITE MICROCLIMATE ----------

def map_site_microclimate(label: str) -> int:
    mapping = {
        "high_rainfall": 0,
        "persistent_mist_fog": 1,
        "within_stand": 2,
        "plantation_edge": 3,
    }
    return mapping[label]
