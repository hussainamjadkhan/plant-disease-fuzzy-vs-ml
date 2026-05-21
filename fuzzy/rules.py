"""
rules.py

Fuzzy rule base for eucalyptus disease diagnosis.

Rules are encoded as pure data structures (no skfuzzy ctrl.Rule).
Each rule is a dict with:
  - "antecedent":   nested tuple describing the fuzzy condition
  - "consequent":   disease key (string)
  - "description":  human-readable explanation

Antecedent format (recursive):
  Leaf node  :  ("variable_name", "term_name")
  AND node   :  ("AND", clause1, clause2, ...)
  OR  node   :  ("OR",  clause1, clause2, ...)

This declarative representation lets the controller evaluate firing
strengths manually — avoiding the old design flaw of placing
categorical diseases on a single continuous defuzzification axis.
"""

# ------------------------------------------------------------------ #
#  Human-readable disease labels (shared by controller & UIs)
# ------------------------------------------------------------------ #
DISEASE_LABELS = {
    "cylindro_leaf_blight":      "Cylindrocladium leaf & shoot blight",
    "c_eucalypti":               "Cylindrocladium eucalypti infection",
    "c_reteaudii":               "Cylindrocladium reteaudii infection",
    "aulographina_eucalypti":    "Aulographina eucalypti leaf spot",
    "microsphaeropsis_globulosa": "Microsphaeropsis globulosa leaf blight",
    "coniella_fragariae":        "Coniella fragariae infection",
    "cryphonectria_gyrosa":      "Cryphonectria gyrosa canker",
    "coniothyrium_canker":       "Coniothyrium canker",
    "pink_disease":              "Erythricium salmonicolor (Pink disease)",
    "pink_high_risk_site":       "Pink disease — High-risk site",
}


# ------------------------------------------------------------------ #
#  Rule base — 25 rules grounded in plant pathology
# ------------------------------------------------------------------ #
RULES = [
    # === Cylindrocladium leaf & shoot blight ========================
    {
        "antecedent": (
            "AND",
            ("leaf_spot", "choc_grey_irregular"),
            ("leaf_coverage", "much_of_leaf"),
        ),
        "consequent": "cylindro_leaf_blight",
        "description": (
            "Irregular chocolate-brown/greyish spots covering much "
            "of leaf area → Cylindrocladium leaf blight"
        ),
    },
    {
        "antecedent": (
            "OR",
            ("fruiting_body", "cup_shaped"),
            ("fruiting_body", "moist"),
            ("fruiting_body", "pigmented_margins"),
        ),
        "consequent": "cylindro_leaf_blight",
        "description": (
            "Fruiting bodies cup-shaped / moist / pigmented margins "
            "→ Cylindrocladium leaf blight"
        ),
    },
    {
        "antecedent": (
            "OR",
            ("microscopic", "pigmented_chlamydospores"),
            ("microscopic", "swollen_hyphal_cells"),
        ),
        "consequent": "cylindro_leaf_blight",
        "description": (
            "Pigmented chlamydospores or swollen hyphal cells "
            "→ Cylindrocladium (soil-survival type)"
        ),
    },
    {
        "antecedent": (
            "OR",
            ("spore_presence", "white_spores_margin"),
            ("spore_presence", "white_spores_necrotic"),
        ),
        "consequent": "cylindro_leaf_blight",
        "description": (
            "Shining white spores on lesion margin / necrotic areas "
            "→ Cylindrocladium leaf blight"
        ),
    },
    {
        "antecedent": (
            "AND",
            ("OR", ("humidity", "high_humidity"), ("humidity", "frequent_rain")),
            ("leaf_coverage", "entire_leaf"),
        ),
        "consequent": "cylindro_leaf_blight",
        "description": (
            "High humidity/rainfall + entire leaf covered by lesions "
            "→ Cylindrocladium leaf blight"
        ),
    },

    # === C. eucalypti ===============================================
    {
        "antecedent": ("leaf_spot", "vary_shape_color_both_sides"),
        "consequent": "c_eucalypti",
        "description": (
            "Leaf spots on both sides, varying in shape and colour "
            "→ C. eucalypti infection"
        ),
    },
    {
        "antecedent": (
            "OR",
            ("location", "lower_crowns"),
            ("location", "coppice_shoots"),
        ),
        "consequent": "c_eucalypti",
        "description": (
            "Fungal symptoms on lower crowns / coppice shoots "
            "→ C. eucalypti infection"
        ),
    },

    # === C. reteaudii ===============================================
    {
        "antecedent": (
            "AND",
            ("leaf_spot", "grey_water_soaked"),
            ("location", "young_leaves"),
        ),
        "consequent": "c_reteaudii",
        "description": (
            "Greyish water-soaked spots on young leaves "
            "→ C. reteaudii infection"
        ),
    },

    # === Aulographina eucalypti =====================================
    {
        "antecedent": ("leaf_spot", "dark_corky"),
        "consequent": "aulographina_eucalypti",
        "description": (
            "Dark brown 'corky' leaf spots with hysterothecia "
            "→ Aulographina eucalypti"
        ),
    },

    # === Microsphaeropsis globulosa =================================
    {
        "antecedent": ("leaf_spot", "large_brown_purple_margin"),
        "consequent": "microsphaeropsis_globulosa",
        "description": (
            "Large brown lesions with raised purple margins "
            "→ Microsphaeropsis globulosa"
        ),
    },

    # === Coniella fragariae =========================================
    {
        "antecedent": ("leaf_spot", "med_large_reddish_brown"),
        "consequent": "coniella_fragariae",
        "description": (
            "Medium to large reddish-brown lesions / partially curled "
            "→ Coniella fragariae"
        ),
    },

    # === Cryphonectria gyrosa =======================================
    {
        "antecedent": ("fruiting_dead", "perithecia_pycnidia"),
        "consequent": "cryphonectria_gyrosa",
        "description": (
            "Perithecia + Dendrophoma pycnidia at margins of "
            "recently-dead branches → Cryphonectria gyrosa"
        ),
    },
    {
        "antecedent": ("stem_discoloration", "red_brown_kino"),
        "consequent": "cryphonectria_gyrosa",
        "description": (
            "Stems discoloured deep red/brown (kino secretion) "
            "→ Cryphonectria gyrosa canker"
        ),
    },
    {
        "antecedent": (
            "AND",
            ("fruiting_dead", "globose_necks"),
            ("OR", ("humidity", "high_humidity"), ("humidity", "frequent_rain")),
        ),
        "consequent": "cryphonectria_gyrosa",
        "description": (
            "Globose forms under bark with protruding necks in humid "
            "weather → Cryphonectria gyrosa (ascospore discharge)"
        ),
    },

    # === Coniothyrium canker ========================================
    {
        "antecedent": ("competition_stress", "severely_suppressed"),
        "consequent": "coniothyrium_canker",
        "description": (
            "Trees severely suppressed by vigorous neighbours "
            "→ Coniothyrium canker"
        ),
    },
    {
        "antecedent": (
            "AND",
            ("canker", "discrete_sunken"),
            ("location", "young_tops"),
        ),
        "consequent": "coniothyrium_canker",
        "description": (
            "Discrete black/dark-brown sunken lesions on young green "
            "tops → initial Coniothyrium canker"
        ),
    },
    {
        "antecedent": ("canker", "large_necrotic"),
        "consequent": "coniothyrium_canker",
        "description": (
            "Lesions numerous and merged into large necrotic stem "
            "patches → advanced Coniothyrium canker"
        ),
    },

    # === Pink disease (Erythricium salmonicolor) ====================
    {
        "antecedent": (
            "AND",
            ("mycelium", "cobweb_white"),
            ("location", "stem_branch_surface"),
        ),
        "consequent": "pink_disease",
        "description": (
            "White cobweb mycelium on stem/branch surface "
            "→ early Pink disease"
        ),
    },
    {
        "antecedent": ("mycelium", "pink_pustules"),
        "consequent": "pink_disease",
        "description": (
            "Pink pustules / aggregates on bark surface "
            "→ highly diagnostic Pink disease"
        ),
    },
    {
        "antecedent": (
            "AND",
            ("mycelium", "salmon_crust"),
            ("location", "underside_dead_branches"),
        ),
        "consequent": "pink_disease",
        "description": (
            "Salmon-pink encrusting hymenia on underside of dead/dying "
            "branches → definitive Pink disease (teleomorph)"
        ),
    },
    {
        "antecedent": (
            "AND",
            ("mycelium", "orange_red"),
            ("location", "stem_branch_surface"),
        ),
        "consequent": "pink_disease",
        "description": (
            "Orange-red necator stage on upper side of branches "
            "→ late-stage Pink disease"
        ),
    },
    {
        "antecedent": ("canker", "elongated_diffuse"),
        "consequent": "pink_disease",
        "description": (
            "Elongated diffuse canker girdling stem / bark stripped "
            "→ advanced Pink disease"
        ),
    },
    {
        "antecedent": ("epicormic_shoots", "clusters"),
        "consequent": "pink_disease",
        "description": (
            "Clusters of epicormic shoots around stem cankers "
            "→ strong indicator of Pink disease"
        ),
    },
    {
        "antecedent": (
            "AND",
            ("OR", ("humidity", "high_humidity"), ("humidity", "frequent_rain")),
            ("OR", ("terminal_shoot", "blighted"), ("terminal_shoot", "totally_defoliated")),
            ("OR", ("mycelium", "pink_pustules"), ("mycelium", "salmon_crust")),
        ),
        "consequent": "pink_disease",
        "description": (
            "Crown dieback + high humidity + pink mycelial stage "
            "→ Pink disease almost certainly present"
        ),
    },

    # === Pink disease — high-risk site ==============================
    {
        "antecedent": (
            "AND",
            ("OR", ("site_microclimate", "high_rainfall"),
                   ("site_microclimate", "persistent_mist_fog")),
            ("vegetation", "rubber_acacia_citrus_coffee_cacao"),
        ),
        "consequent": "pink_high_risk_site",
        "description": (
            "High-rainfall / persistent mist + rubber/acacia/citrus/"
            "coffee/cacao nearby → very high risk of Pink disease"
        ),
    },
]
