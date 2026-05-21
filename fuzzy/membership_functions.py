"""
membership_functions.py

Triangular membership functions for all 17 fuzzy input variables.

Each linguistic term gets a triangular MF centred on its integer index
within the variable's universe, with ±0.5 spread so adjacent terms
barely overlap (appropriate for categorical-style inputs).

NOTE: The old disease output MFs have been removed.  The controller
now uses rule firing strengths directly — no defuzzification needed.
"""

import skfuzzy as fuzz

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


def build_membership_functions():
    """Assign triangular MFs to every linguistic term of every variable."""

    # ============================================================== #
    # 1) Leaf Spot Appearance  (universe 0..6)
    # ============================================================== #
    leaf_spot['none'] = fuzz.trimf(leaf_spot.universe, [-0.5, 0, 0.5])
    leaf_spot['choc_grey_irregular'] = fuzz.trimf(leaf_spot.universe, [0.5, 1, 1.5])
    leaf_spot['grey_water_soaked'] = fuzz.trimf(leaf_spot.universe, [1.5, 2, 2.5])
    leaf_spot['dark_corky'] = fuzz.trimf(leaf_spot.universe, [2.5, 3, 3.5])
    leaf_spot['med_large_reddish_brown'] = fuzz.trimf(leaf_spot.universe, [3.5, 4, 4.5])
    leaf_spot['large_brown_purple_margin'] = fuzz.trimf(leaf_spot.universe, [4.5, 5, 5.5])
    leaf_spot['vary_shape_color_both_sides'] = fuzz.trimf(
        leaf_spot.universe, [5.5, 6, 6.5]
    )

    # ============================================================== #
    # 2) Leaf Coverage by Lesions  (universe 0..4)
    # ============================================================== #
    leaf_coverage['none'] = fuzz.trimf(leaf_coverage.universe, [-0.5, 0, 0.5])
    leaf_coverage['margin_only'] = fuzz.trimf(leaf_coverage.universe, [0.5, 1, 1.5])
    leaf_coverage['partial'] = fuzz.trimf(leaf_coverage.universe, [1.5, 2, 2.5])
    leaf_coverage['much_of_leaf'] = fuzz.trimf(leaf_coverage.universe, [2.5, 3, 3.5])
    leaf_coverage['entire_leaf'] = fuzz.trimf(leaf_coverage.universe, [3.5, 4, 4.5])

    # ============================================================== #
    # 3) Terminal Shoot Condition  (universe 0..2)
    # ============================================================== #
    terminal_shoot['totally_defoliated'] = fuzz.trimf(
        terminal_shoot.universe, [-0.5, 0, 0.5]
    )
    terminal_shoot['blighted'] = fuzz.trimf(terminal_shoot.universe, [0.5, 1, 1.5])
    terminal_shoot['healthy'] = fuzz.trimf(terminal_shoot.universe, [1.5, 2, 2.5])

    # ============================================================== #
    # 4) Fruiting Body Morphology  (universe 0..4)
    # ============================================================== #
    fruiting_body['none'] = fuzz.trimf(fruiting_body.universe, [-0.5, 0, 0.5])
    fruiting_body['cup_shaped'] = fuzz.trimf(fruiting_body.universe, [0.5, 1, 1.5])
    fruiting_body['moist'] = fuzz.trimf(fruiting_body.universe, [1.5, 2, 2.5])
    fruiting_body['pigmented_margins'] = fuzz.trimf(
        fruiting_body.universe, [2.5, 3, 3.5]
    )
    fruiting_body['creamy_macroconidia'] = fuzz.trimf(
        fruiting_body.universe, [3.5, 4, 4.5]
    )

    # ============================================================== #
    # 5) Spore Presence on Lesions  (universe 0..2)
    # ============================================================== #
    spore_presence['none'] = fuzz.trimf(spore_presence.universe, [-0.5, 0, 0.5])
    spore_presence['white_spores_margin'] = fuzz.trimf(
        spore_presence.universe, [0.5, 1, 1.5]
    )
    spore_presence['white_spores_necrotic'] = fuzz.trimf(
        spore_presence.universe, [1.5, 2, 2.5]
    )

    # ============================================================== #
    # 6) Environmental Humidity / Rainfall  (universe 0..2)
    # ============================================================== #
    humidity['low_dry'] = fuzz.trimf(humidity.universe, [-0.5, 0, 0.5])
    humidity['high_humidity'] = fuzz.trimf(humidity.universe, [0.5, 1, 1.5])
    humidity['frequent_rain'] = fuzz.trimf(humidity.universe, [1.5, 2, 2.5])

    # ============================================================== #
    # 7) Infection Location on Tree  (universe 0..6)
    # ============================================================== #
    location['lower_crowns'] = fuzz.trimf(location.universe, [-0.5, 0, 0.5])
    location['coppice_shoots'] = fuzz.trimf(location.universe, [0.5, 1, 1.5])
    location['young_leaves'] = fuzz.trimf(location.universe, [1.5, 2, 2.5])
    location['young_tops'] = fuzz.trimf(location.universe, [2.5, 3, 3.5])
    location['stem_branch_surface'] = fuzz.trimf(location.universe, [3.5, 4, 4.5])
    location['underside_dead_branches'] = fuzz.trimf(location.universe, [4.5, 5, 5.5])
    location['unknown'] = fuzz.trimf(location.universe, [5.5, 6, 6.5])

    # ============================================================== #
    # 8) Mycelium Appearance (Stem/Branch)  (universe 0..4)
    # ============================================================== #
    mycelium['none'] = fuzz.trimf(mycelium.universe, [-0.5, 0, 0.5])
    mycelium['cobweb_white'] = fuzz.trimf(mycelium.universe, [0.5, 1, 1.5])
    mycelium['pink_pustules'] = fuzz.trimf(mycelium.universe, [1.5, 2, 2.5])
    mycelium['salmon_crust'] = fuzz.trimf(mycelium.universe, [2.5, 3, 3.5])
    mycelium['orange_red'] = fuzz.trimf(mycelium.universe, [3.5, 4, 4.5])

    # ============================================================== #
    # 9) Canker Type  (universe 0..4)
    #    BUG FIX: universe extended to include 'none' (index 0)
    #    and 'basal' (index 4) which was previously out-of-range.
    # ============================================================== #
    canker['none'] = fuzz.trimf(canker.universe, [-0.5, 0, 0.5])
    canker['elongated_diffuse'] = fuzz.trimf(canker.universe, [0.5, 1, 1.5])
    canker['discrete_sunken'] = fuzz.trimf(canker.universe, [1.5, 2, 2.5])
    canker['large_necrotic'] = fuzz.trimf(canker.universe, [2.5, 3, 3.5])
    canker['basal'] = fuzz.trimf(canker.universe, [3.5, 4, 4.5])

    # ============================================================== #
    # 10) Epicormic Shoot Formation  (universe 0..1)
    # ============================================================== #
    epicormic_shoots['none'] = fuzz.trimf(epicormic_shoots.universe, [-0.5, 0, 0.5])
    epicormic_shoots['clusters'] = fuzz.trimf(epicormic_shoots.universe, [0.5, 1, 1.5])

    # ============================================================== #
    # 11) Stem Discoloration  (universe 0..1)
    # ============================================================== #
    stem_discoloration['none'] = fuzz.trimf(
        stem_discoloration.universe, [-0.5, 0, 0.5]
    )
    stem_discoloration['red_brown_kino'] = fuzz.trimf(
        stem_discoloration.universe, [0.5, 1, 1.5]
    )

    # ============================================================== #
    # 12) Fruiting Structures on Dead Tissue  (universe 0..2)
    # ============================================================== #
    fruiting_dead['none'] = fuzz.trimf(fruiting_dead.universe, [-0.5, 0, 0.5])
    fruiting_dead['perithecia_pycnidia'] = fuzz.trimf(
        fruiting_dead.universe, [0.5, 1, 1.5]
    )
    fruiting_dead['globose_necks'] = fuzz.trimf(fruiting_dead.universe, [1.5, 2, 2.5])

    # ============================================================== #
    # 13) Microscopic Fungal Structures  (universe 0..5)
    # ============================================================== #
    microscopic['clamp_connections'] = fuzz.trimf(
        microscopic.universe, [-0.5, 0, 0.5]
    )
    microscopic['basidia_basidiospores'] = fuzz.trimf(
        microscopic.universe, [0.5, 1, 1.5]
    )
    microscopic['conidiogenous_conidia'] = fuzz.trimf(
        microscopic.universe, [1.5, 2, 2.5]
    )
    microscopic['pigmented_chlamydospores'] = fuzz.trimf(
        microscopic.universe, [2.5, 3, 3.5]
    )
    microscopic['swollen_hyphal_cells'] = fuzz.trimf(
        microscopic.universe, [3.5, 4, 4.5]
    )
    microscopic['septate_ascospores'] = fuzz.trimf(
        microscopic.universe, [4.5, 5, 5.5]
    )

    # ============================================================== #
    # 14) Tree Competition Stress  (universe 0..1)
    # ============================================================== #
    competition_stress['severely_suppressed'] = fuzz.trimf(
        competition_stress.universe, [-0.5, 0, 0.5]
    )
    competition_stress['not_suppressed'] = fuzz.trimf(
        competition_stress.universe, [0.5, 1, 1.5]
    )

    # ============================================================== #
    # 15) Surrounding Vegetation  (universe 0..1)
    # ============================================================== #
    vegetation['none'] = fuzz.trimf(vegetation.universe, [-0.5, 0, 0.5])
    vegetation['rubber_acacia_citrus_coffee_cacao'] = fuzz.trimf(
        vegetation.universe, [0.5, 1, 1.5]
    )

    # ============================================================== #
    # 16) Site Humidity Microclimate  (universe 0..3)
    # ============================================================== #
    site_microclimate['high_rainfall'] = fuzz.trimf(
        site_microclimate.universe, [-0.5, 0, 0.5]
    )
    site_microclimate['persistent_mist_fog'] = fuzz.trimf(
        site_microclimate.universe, [0.5, 1, 1.5]
    )
    site_microclimate['within_stand'] = fuzz.trimf(
        site_microclimate.universe, [1.5, 2, 2.5]
    )
    site_microclimate['plantation_edge'] = fuzz.trimf(
        site_microclimate.universe, [2.5, 3, 3.5]
    )

    # ============================================================== #
    # 17) Kino Pocket Formation  (universe 0..1)
    # ============================================================== #
    kino_pocket['absent'] = fuzz.trimf(kino_pocket.universe, [-0.5, 0, 0.5])
    kino_pocket['present'] = fuzz.trimf(kino_pocket.universe, [0.5, 1, 1.5])
