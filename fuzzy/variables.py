"""
variables.py

All fuzzy input (Antecedent) variables for the eucalyptus
leaf / stem disease diagnosis system.

Each variable is defined on an integer universe:
0, 1, 2, ...  where each integer corresponds to ONE linguistic value
from the "Possible Values" list in the report.

NOTE (Design Fix):
  The OUTPUT is no longer a single ctrl.Consequent mapped to disease
  indices 0–10.  That approach placed unrelated categorical diseases
  on a single continuous axis, making centroid defuzzification
  meaningless (averaging between unrelated organisms).

  Instead, the controller now evaluates rule firing strengths and
  reports a per-disease confidence score.  No Consequent variable
  is needed.
"""

import numpy as np
from skfuzzy import control as ctrl

# 1) Leaf Spot Appearance (7 values)
# 0: None
# 1: Irregular chocolate-brown/greyish
# 2: Greyish water-soaked
# 3: Dark brown 'corky'
# 4: Medium to large reddish-brown
# 5: Large brown with raised purple margins
# 6: Vary in shape and color (both sides)
leaf_spot = ctrl.Antecedent(np.arange(0, 7, 1), "leaf_spot")


# 2) Leaf Coverage by Lesions (5 values)
# 0: None
# 1: Margin only
# 2: Partial
# 3: Much of leaf area
# 4: Entire leaf area (necrotic)
leaf_coverage = ctrl.Antecedent(np.arange(0, 5, 1), "leaf_coverage")


# 3) Terminal Shoot Condition (3 values)
# 0: Totally defoliated
# 1: Blighted
# 2: Healthy
terminal_shoot = ctrl.Antecedent(np.arange(0, 3, 1), "terminal_shoot")


# 4) Fruiting Body Morphology (5 values)
# 0: None
# 1: Cup-shaped
# 2: Moist
# 3: Pigmented margins
# 4: Bearing creamy macroconidia
fruiting_body = ctrl.Antecedent(np.arange(0, 5, 1), "fruiting_body")


# 5) Spore Presence on Lesions (3 values)
# 0: None
# 1: Large numbers of shining white spores on margin
# 2: Large numbers of shining white spores on older necrotic areas
spore_presence = ctrl.Antecedent(np.arange(0, 3, 1), "spore_presence")


# 6) Environmental Humidity / Rainfall (3 values)
# 0: Low/dry
# 1: High humidity
# 2: Frequent rainfall
humidity = ctrl.Antecedent(np.arange(0, 3, 1), "humidity")


# 7) Infection Location on Tree (7 values)
# 0: Lower crowns
# 1: Coppice shoots
# 2: Young leaves
# 3: Young green tissue at tops
# 4: Stem/branch surface
# 5: Underside of dead branches
# 6: Unknown / not observed
location = ctrl.Antecedent(np.arange(0, 7, 1), "location")


# 8) Mycelium Appearance (Stem/Branch) (5 values)
# 0: None
# 1: White to creamy-white silky/sparse "cobweb"
# 2: Pink pustules/aggregates
# 3: Salmon-pink encrusting hymenia
# 4: Orange-red necator stage
mycelium = ctrl.Antecedent(np.arange(0, 5, 1), "mycelium")


# 9) Canker Type (5 values)
# 0: None
# 1: Elongated diffuse canker (girdling)
# 2: Discrete black/dark brown sunken lesions
# 3: Large necrotic patches (merged)
# 4: Basal cankers
canker = ctrl.Antecedent(np.arange(0, 5, 1), "canker")


# 10) Epicormic Shoot Formation (2 values)
# 0: None
# 1: Clusters around cankers
epicormic_shoots = ctrl.Antecedent(np.arange(0, 2, 1), "epicormic_shoots")


# 11) Stem Discoloration (2 values)
# 0: None
# 1: Deep red or brown (kino secretion)
stem_discoloration = ctrl.Antecedent(np.arange(0, 2, 1), "stem_discoloration")


# 12) Fruiting Structures on Dead Tissue (3 values)
# 0: None
# 1: Both perithecia and Dendrophoma pycnidia at margins of recently-dead branches
# 2: Globose forms under bark with protruding necks (humid weather)
fruiting_dead = ctrl.Antecedent(np.arange(0, 3, 1), "fruiting_dead")


# 13) Microscopic Fungal Structures (6 values)
# 0: Hyphae with clamp connections
# 1: Basidia + basidiospores
# 2: Conidiogenous cells + conidia
# 3: Pigmented chlamydospores
# 4: Swollen hyphal cells
# 5: Septate ascospores discharged
microscopic = ctrl.Antecedent(np.arange(0, 6, 1), "microscopic")


# 14) Tree Competition Stress (2 values)
# 0: Severely suppressed by vigorous neighbors
# 1: Not suppressed
competition_stress = ctrl.Antecedent(
    np.arange(0, 2, 1), "competition_stress"
)


# 15) Surrounding Vegetation (2 values)
# 0: None
# 1: Rubber, acacia, citrus, coffee, cacao
vegetation = ctrl.Antecedent(np.arange(0, 2, 1), "vegetation")


# 16) Site Humidity Microclimate (4 values)
# 0: High-rainfall area
# 1: Persistent mist/fog
# 2: Within stand (higher humidity)
# 3: Plantation edge
site_microclimate = ctrl.Antecedent(
    np.arange(0, 4, 1), "site_microclimate"
)


# 17) Kino Pocket Formation (2 values)
# 0: Absent
# 1: Present in wood
kino_pocket = ctrl.Antecedent(np.arange(0, 2, 1), "kino_pocket")
