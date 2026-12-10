"""Naive Bayes country model (v1).

Structure: Country is the parent of every clue, and the clues are assumed
to be independent of each other once the country is known. Bayes' rule
then gives

    P(Country | e1, ..., en) = alpha * P(Country) * prod_i P(e_i | Country)

where alpha is the normalizing constant that makes the posterior sum to 1.

The code computes this one step at a time and keeps every intermediate
number (prior, each likelihood, unnormalized product, posterior) so the
calculation can be shown and checked by hand.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

TOLERANCE = 1e-6


class InconsistentEvidence(ValueError):
    """Raised when every country gets probability 0 from the evidence."""


@dataclass
class Clue:
    name: str
    question: str
    values: list[str]
    # cpt[country][value] = P(clue = value | Country = country)
    cpt: dict[str, dict[str, float]]


@dataclass
class TraceRow:
    country: str
    prior: float
    likelihoods: dict[str, float]  # clue name -> P(observed value | country)
    unnormalized: float  # prior * product of likelihoods
    posterior: float  # unnormalized * alpha


@dataclass
class NaiveBayesModel:
    countries: list[str]
    prior: dict[str, float]
    clues: dict[str, Clue]

    @classmethod
    def from_json(cls, path: str | Path) -> "NaiveBayesModel":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        countries = list(raw["countries"])
        # No prior given -> uniform prior over the countries.
        prior = raw.get("prior") or {c: 1 / len(countries) for c in countries}
        clues = {
            name: Clue(
                name=name,
                question=spec["question"],
                values=list(spec["values"]),
                cpt=spec["cpt"],
            )
            for name, spec in raw["clues"].items()
        }
        model = cls(countries=countries, prior=prior, clues=clues)
        model.validate()
        return model

    def validate(self) -> None:
        """Check that every distribution is complete and sums to 1."""
        problems = []

        if set(self.prior) != set(self.countries):
            problems.append("prior must list exactly the countries")
        elif abs(sum(self.prior.values()) - 1) > TOLERANCE:
            problems.append(f"prior sums to {sum(self.prior.values()):.4f}, not 1")

        for clue in self.clues.values():
            for country in self.countries:
                row = clue.cpt.get(country)
                if row is None:
                    problems.append(f"{clue.name}: no row for {country}")
                    continue
                if set(row) != set(clue.values):
                    problems.append(
                        f"{clue.name}/{country}: values {sorted(row)} "
                        f"should be {sorted(clue.values)}"
                    )
                    continue
                total = sum(row.values())
                if abs(total - 1) > TOLERANCE:
                    problems.append(f"{clue.name}/{country}: sums to {total:.4f}, not 1")

        if problems:
            raise ValueError("Invalid model:\n  " + "\n  ".join(problems))

    def posterior_with_trace(self, evidence: dict[str, str]) -> list[TraceRow]:
        """Return P(Country | evidence) for every country, with each step kept.

        evidence maps a clue name to its observed value,
        for example {"driving_side": "left"}.
        Rows are sorted from most to least likely.
        """
        for name, value in evidence.items():
            if name not in self.clues:
                raise KeyError(f"unknown clue: {name}")
            if value not in self.clues[name].values:
                raise KeyError(f"unknown value {value!r} for clue {name}")

        # Step 1: prior * likelihood of each observed clue.
        rows = []
        for country in self.countries:
            likelihoods = {
                name: self.clues[name].cpt[country][value]
                for name, value in evidence.items()
            }
            unnormalized = self.prior[country]
            for p in likelihoods.values():
                unnormalized *= p
            rows.append(
                TraceRow(country, self.prior[country], likelihoods, unnormalized, 0.0)
            )

        # Step 2: normalize. alpha = 1 / sum of the unnormalized values.
        total = sum(row.unnormalized for row in rows)
        if total == 0:
            raise InconsistentEvidence(
                "No country is consistent with all of these clues. "
                "One of them may have been misread."
            )
        alpha = 1 / total
        for row in rows:
            row.posterior = row.unnormalized * alpha

        return sorted(rows, key=lambda r: r.posterior, reverse=True)

    def posterior(self, evidence: dict[str, str]) -> dict[str, float]:
        """Return P(Country | evidence) as {country: probability}."""
        return {row.country: row.posterior for row in self.posterior_with_trace(evidence)}
