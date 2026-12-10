"""Command-line agent: take readings, update beliefs, report fire risk."""

from __future__ import annotations

import argparse
from pathlib import Path

from .network import BayesNet, InconsistentEvidence, Result

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "v1_starter.json"
TARGET, TARGET_VALUE = "large_fire", "yes"

# Risk levels by P(large fire). Starter cut-offs: set these from your sources.
RISK_LEVELS = [(0.01, "LOW"), (0.03, "MODERATE"), (0.08, "HIGH"), (float("inf"), "EXTREME")]


def risk_level(p: float) -> str:
    return next(name for cutoff, name in RISK_LEVELS if p < cutoff)


def contributions(net: BayesNet, evidence: dict[str, str]) -> list[tuple[str, float]]:
    """How much each reading moves P(large fire): with it minus without it."""
    p_all = net.posterior(TARGET, evidence)[TARGET_VALUE]
    changes = []
    for name in evidence:
        rest = {k: v for k, v in evidence.items() if k != name}
        p_without = net.posterior(TARGET, rest)[TARGET_VALUE]
        changes.append((f"{name}={evidence[name]}", p_all - p_without))
    return sorted(changes, key=lambda c: abs(c[1]), reverse=True)


def print_trace(result: Result) -> None:
    """Print every term of the enumeration sum, grouped by query value."""
    print(f"\nEnumeration for P({result.query} | readings):")
    for x, total in result.unnormalized.items():
        print(f"\n  {result.query} = {x}")
        for term in (t for t in result.terms if t.query_value == x):
            hidden = ", ".join(f"{k}={v}" for k, v in term.hidden.items()) or "(nothing hidden)"
            numbers = " x ".join(f"{p:.4g}" for _, p in term.factors)
            print(f"    {hidden:<45} {numbers} = {term.product:.6g}")
        print(f"    sum = {total:.6g}")
    z = sum(result.unnormalized.values())
    print(f"\n  alpha = 1 / {z:.6g}")
    print(f"  multiplications: {result.multiplications}")
    print("  (Priors of observed readings appear in every term, so normalizing cancels them.)")


def report(net: BayesNet, evidence: dict[str, str], trace: bool) -> None:
    try:
        result = net.enumerate_ask(TARGET, evidence)
    except InconsistentEvidence as err:
        print(f"\n{err}")
        return
    if trace:
        print_trace(result)

    readings = ", ".join(f"{k}={v}" for k, v in evidence.items()) or "none"
    p = result.distribution[TARGET_VALUE]
    print(f"\nReadings: {readings}")
    print(f"P(large fire) = {p:.2%}  ->  {risk_level(p)}")

    for hidden in ("fuel_moisture", "santa_ana"):
        if hidden in net.nodes and hidden not in evidence:
            dist = net.posterior(hidden, evidence)
            parts = " | ".join(f"{v} {q:.0%}" for v, q in dist.items())
            print(f"{hidden}: {parts}")

    if evidence:
        changes = contributions(net, evidence)
        parts = ", ".join(f"{name} ({delta * 100:+.2f} points)" for name, delta in changes)
        print(f"Effect of each reading: {parts}")


def choose(prompt: str, options: list[str]) -> str | None:
    for i, option in enumerate(options, 1):
        print(f"  {i}. {option}")
    answer = input(f"{prompt} (number, or Enter to go back): ").strip()
    if answer.isdigit() and 1 <= int(answer) <= len(options):
        return options[int(answer) - 1]
    return None


def interactive(net: BayesNet, trace: bool) -> None:
    readings = [n for n in net.order if net.nodes[n].question]
    evidence: dict[str, str] = {}
    help_text = "Commands: s = set a reading, u = unset one, t = toggle trace, r = reset, q = quit"
    print(help_text)
    report(net, evidence, trace)

    while True:
        command = input("\n> ").strip().lower()
        if command == "q":
            return
        if command == "s":
            name = choose("Reading", readings)
            if name is None:
                continue
            print(net.nodes[name].question)
            value = choose("Value", net.nodes[name].values)
            if value is None:
                continue
            evidence[name] = value
        elif command == "u":
            if not evidence:
                print("No readings set.")
                continue
            name = choose("Unset", list(evidence))
            if name is None:
                continue
            del evidence[name]
        elif command == "r":
            evidence.clear()
        elif command == "t":
            trace = not trace
            print(f"Trace {'on' if trace else 'off'}.")
            continue
        else:
            print(help_text)
            continue
        report(net, evidence, trace)


def parse_readings(pairs: list[str]) -> dict[str, str]:
    evidence = {}
    for pair in pairs:
        name, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"--set expects name=value, got {pair!r}")
        evidence[name.strip()] = value.strip()
    return evidence


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate wildfire risk with a Bayesian network.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="path to the network JSON file")
    parser.add_argument("--trace", action="store_true", help="print every term of the enumeration")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help="a reading, e.g. --set wind_speed=high (repeatable). Runs once and exits.",
    )
    args = parser.parse_args()

    net = BayesNet.from_json(args.model)
    if args.set:
        evidence = parse_readings(args.set)
        try:
            net.check_evidence(evidence)
        except KeyError as err:
            raise SystemExit(err.args[0]) from None
        report(net, evidence, args.trace)
    else:
        interactive(net, args.trace)


if __name__ == "__main__":
    main()
