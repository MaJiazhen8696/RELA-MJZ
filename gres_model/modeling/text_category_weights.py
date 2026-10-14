# Order follows SUPERCLASS_NAMES in categories.py.
# gRefCOCO train: w_c = min(3, sqrt(95793 / n_c)).
# n_c counts expressions containing the superclass, once per expression.
# Set all weights to 1.0 for the unweighted BCE baseline.
TEXT_CATEGORY_POS_WEIGHTS = (
    1.0,     # person: 95793
    1.8942,  # animal: 26697
    2.5903,  # vehicle: 14277
    2.2674,  # food: 18633
    3.0,     # kitchen: 7583
    2.8420,  # furniture: 11860
    3.0,     # indoor: 5762
    3.0,     # appliance: 1286
    3.0,     # electronic: 3925
    3.0,     # outdoor: 1823
    3.0,     # accessory: 4299
    3.0,     # sports: 1470
)
