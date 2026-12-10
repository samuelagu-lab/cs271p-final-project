"""Command-line agent loop: perceive a clue, update beliefs, act."""

from __future__ import annotations

import argparse
from pathlib import Path

from .network import InconsistentEvidence, NaiveBayesModel, TraceRow

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data" / "starter_countries.json"
TOP_K = 5
BAR_WIDTH = 30


def show_beliefs(rows: list[TraceRow], threshold: float) -> None:
    print("\nMost likely countries:")
    for row in rows[:TOP_K]:
        bar = "#" * round(row.posterior * BAR_WIDTH)
        print(f"  {row.country:<20} {row.posterior:6.1%}  {bar}")
    best = rows[0]
    if best.posterior >= threshold:
        print(f"\nConfident guess: {best.country} ({best.posterior:.1%})")


def show_trace(rows: list[TraceRow], evidence: dict[str, str]) -> None:
    """Print the full Bayes'-rule calculation, one row per country."""
    clue_names = list(evidence)
    header = ["Country", "Prior"] + [f"P({evidence[n]}|C)" for n in clue_names]
    header += ["Product", "Posterior"]
    print("\n" + " | ".join(f"{h:>14}" for h in header))
    for row in rows:
        cells = [row.country[:14], f"{row.prior:.4f}"]
        cells += [f"{row.likelihoods[n]:.4f}" for n in clue_names]
        cells += [f"{row.unnormalized:.6f}", f"{row.posterior:.4f}"]
        print(" | ".join(f"{c:>14}" for c in cells))
    total = sum(r.unnormalized for r in rows)
    print(f"\nalpha = 1 / {total:.6f} = {1 / total:.4f}")


def choose(prompt: str, options: list[str]) -> str | None:
    """Ask the user to pick one option by number. Returns None to go back."""
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    answer = input(f"{prompt} (number, or Enter to go back): ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1]
    return None


def run(model: NaiveBayesModel, trace: bool, threshold: float) -> None:
    evidence: dict[str, str] = {}
    print(f"Loaded {len(model.countries)} countries and {len(model.clues)} clue types.")
    print("Commands: c = report a clue, t = toggle trace, r = reset, q = quit")
    show_beliefs(model.posterior_with_trace(evidence), threshold)

    while True:
        command = input("\n> ").strip().lower()
        if command == "q":
            return
        if command == "r":
            evidence.clear()
            print("Evidence cleared.")
        elif command == "t":
            trace = not trace
            print(f"Trace {'on' if trace else 'off'}.")
            continue
        elif command == "c":
            remaining = [n for n in model.clues if n not in evidence]
            if not remaining:
                print("Every clue has been reported.")
                continue
            print("Which clue did you see?")
            name = choose("Clue", [model.clues[n].question for n in remaining])
            if name is None:
                continue
            clue = next(c for c in model.clues.values() if c.question == name)
            value = choose("Value", clue.values)
            if value is None:
                continue
            evidence[clue.name] = value
        else:
            print("Commands: c = report a clue, t = toggle trace, r = reset, q = quit")
            continue

        try:
            rows = model.posterior_with_trace(evidence)
        except InconsistentEvidence as err:
            print(f"\n{err}")
            print("Press r to reset.")
            continue
        if trace and evidence:
            show_trace(rows, evidence)
        show_beliefs(rows, threshold)


def main() -> None:
    parser = argparse.ArgumentParser(description="Guess a Street View country from clues.")
    parser.add_argument("--data", default=DEFAULT_DATA, help="path to the model JSON file")
    parser.add_argument("--trace", action="store_true", help="print each Bayes'-rule step")
    parser.add_argument(
        "--threshold", type=float, default=0.8, help="probability needed to commit to a guess"
    )
    args = parser.parse_args()
    run(NaiveBayesModel.from_json(args.data), args.trace, args.threshold)


if __name__ == "__main__":
    main()
