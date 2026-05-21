from fuzzy.controller import diagnose
from utils.visuals import print_menu, print_result
from utils.mapping import (
    map_leaf_spot,
    map_leaf_coverage,
    map_humidity,
    map_location,
    map_mycelium,
    map_canker,
    map_terminal_shoot,
)


def main():
    print("=== Eucalyptus Disease Diagnosis (Fuzzy Logic System) ===")

    while True:
        # 1) Leaf Spot Appearance
        leaf_spot_label = print_menu("Leaf Spot Appearance", [
            "none",
            "choc_grey_irregular",
            "grey_water_soaked",
            "dark_corky",
            "med_large_reddish_brown",
            "large_brown_purple_margin",
            "vary_shape_color_both_sides",
        ])

        # 2) Leaf Coverage
        leaf_coverage_label = print_menu("Leaf Coverage", [
            "none",
            "margin_only",
            "partial",
            "much_of_leaf",
            "entire_leaf",
        ])

        # 3) Humidity / Rainfall
        humidity_label = print_menu("Humidity / Rainfall", [
            "low_dry",
            "high_humidity",
            "frequent_rain",
        ])

        # 4) Infection Location on Tree
        location_label = print_menu("Location of Symptoms on Tree", [
            "lower_crowns",
            "coppice_shoots",
            "young_leaves",
            "young_tops",
            "stem_branch_surface",
            "underside_dead_branches",
            "unknown",
        ])

        # 5) Mycelium Appearance
        mycelium_label = print_menu("Mycelium Appearance on Stem/Branches", [
            "none",
            "cobweb_white",
            "pink_pustules",
            "salmon_crust",
            "orange_red",
        ])

        # 6) Canker Type
        canker_label = print_menu("Canker Type", [
            "none",
            "elongated_diffuse",
            "discrete_sunken",
            "large_necrotic",
            "basal",
        ])

        # 7) Terminal Shoot Condition
        terminal_shoot_label = print_menu("Terminal Shoot Condition", [
            "totally_defoliated",
            "blighted",
            "healthy",
        ])

        # ---------- Map labels -> numeric indices ----------
        inputs = {
            "leaf_spot":        map_leaf_spot(leaf_spot_label),
            "leaf_coverage":    map_leaf_coverage(leaf_coverage_label),
            "humidity":         map_humidity(humidity_label),
            "location":         map_location(location_label),
            "mycelium":         map_mycelium(mycelium_label),
            "canker":           map_canker(canker_label),
            "terminal_shoot":   map_terminal_shoot(terminal_shoot_label),
        }

        # ---------- Run fuzzy diagnosis ----------
        result = diagnose(inputs)

        # ---------- Show result ----------
        print_result(result)

        # ---------- Ask to repeat ----------
        print("\nWould you like to diagnose another sample?")
        print("1. Yes")
        print("2. No (Exit)")

        while True:
            choice = input("Enter choice: ").strip()
            if choice == "1":
                print("\n---------------------------------------------\n")
                break
            elif choice == "2":
                print("\nExiting program. Goodbye!")
                return
            else:
                print("Invalid choice. Enter 1 or 2.")


if __name__ == "__main__":
    main()
