"""
visuals.py

CLI user interaction helpers:
- print_menu: show options and get user's choice
- print_result: display the ranked disease diagnosis
"""

from fuzzy.rules import DISEASE_LABELS


def print_menu(title: str, options: list[str]) -> str:
    """
    Show a numbered menu and return the chosen option *label*.

    Example:
        label = print_menu("Leaf Spot Appearance", [
            "none",
            "choc_grey_irregular",
            ...
        ])
    """
    print(f"\nSelect {title}:")
    for i, opt in enumerate(options, start=1):
        print(f"{i}. {opt}")

    while True:
        try:
            choice = int(input("Enter option number: "))
            if 1 <= choice <= len(options):
                return options[choice - 1]
            else:
                print(f"Please enter a number between 1 and {len(options)}.")
        except ValueError:
            print("Please enter a valid integer.")


def print_result(result: dict) -> None:
    """
    Display the full diagnosis result from controller.diagnose().

    Parameters
    ----------
    result : dict
        Output of ``fuzzy.controller.diagnose()``, containing
        ``diagnosis``, ``diagnosis_label``, ``confidence``,
        ``scores``, and ``rules_fired``.
    """
    print("\n" + "=" * 55)
    print("  DIAGNOSIS RESULT")
    print("=" * 55)

    diagnosis = result["diagnosis"]
    label = result["diagnosis_label"]
    confidence = result["confidence"]

    print(f"\n  Top Diagnosis : {label}")
    print(f"  Confidence    : {confidence:.0%}")

    # Show all scores ranked
    print(f"\n{'─' * 55}")
    print("  Disease Confidence Scores (ranked):")
    print(f"{'─' * 55}")

    sorted_scores = sorted(
        result["scores"].items(), key=lambda x: x[1], reverse=True
    )
    for key, score in sorted_scores:
        bar = "█" * int(score * 20)
        marker = " ◄" if key == diagnosis else ""
        readable = DISEASE_LABELS.get(key, key)
        print(f"  {score:5.1%}  {bar:<20s}  {readable}{marker}")

    # Show which rules fired
    if result["rules_fired"]:
        print(f"\n{'─' * 55}")
        print("  Rules that fired:")
        print(f"{'─' * 55}")
        for rf in result["rules_fired"]:
            print(f"  [{rf['strength']:.0%}]  {rf['description']}")

    print()
