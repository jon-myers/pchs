"""An experiment with changes to the roots of shared tones."""

from harmonic_space import Collection, Transition

TONES = ("1/1", "5/4", "21/16", "3/2", "5/3", "15/8")
CHANGES = ("7/4", "15/14", "5/3", "6/5", "1/1", "8/5", "4/3")


def comparisons() -> list[tuple[str, Transition]]:
    source = Collection.from_ratios(TONES)
    comparisons = []
    for tone in CHANGES:
        if tone in TONES:
            action = f"omit {tone}"
            notes = [t for t in TONES if t != tone]
        else:
            action = f"add {tone}"
            notes = [*TONES, tone]
        comparisons.append((action, Transition(source, Collection.from_ratios(notes))))
    return comparisons


def main() -> None:
    print(f"{'Change':12} {'Motion':12} {'Reinterpreted':18} Entirely reinterpreted")
    for change, step in comparisons():
        shared = len(step.shared_tones)
        partial_or_entire = f"{len(step.reinterpreted_tones)}/{shared}"
        entire = f"{len(step.entirely_reinterpreted_tones)}/{shared}"
        print(f"{change:12} {step.motion:12} {partial_or_entire:18} {entire}")


if __name__ == "__main__":
    main()
