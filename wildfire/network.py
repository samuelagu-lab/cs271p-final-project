"""Discrete Bayesian network with inference by enumeration.

The network stores one conditional probability table (CPT) per node, so the
joint distribution is the product of every node given its parents:

    P(X1, ..., Xn) = prod_i P(Xi | Parents(Xi))

Inference by enumeration answers P(Query | evidence) by summing that product
over every combination of values of the hidden (unobserved) variables, then
normalizing:

    P(Q | e) = alpha * sum_y P(Q, e, y)

The code keeps every term of the sum so the calculation can be printed and
checked by hand. It also counts multiplications, which v2 will use to compare
enumeration with variable elimination.
"""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass
from pathlib import Path

TOLERANCE = 1e-6


class InconsistentEvidence(ValueError):
    """Raised when the evidence has probability 0 under the model."""


@dataclass
class Node:
    name: str
    values: list[str]
    parents: list[str]
    # cpt[(parent values, in the order of self.parents)][value] = P(value | parents)
    cpt: dict[tuple[str, ...], dict[str, float]]
    question: str = ""

    def prob(self, value: str, assignment: dict[str, str]) -> float:
        key = tuple(assignment[p] for p in self.parents)
        return self.cpt[key][value]

    def label(self, assignment: dict[str, str]) -> str:
        """Readable name of the factor, e.g. P(fuel_moisture=dry | humidity=low)."""
        head = f"{self.name}={assignment[self.name]}"
        if not self.parents:
            return f"P({head})"
        given = ", ".join(f"{p}={assignment[p]}" for p in self.parents)
        return f"P({head} | {given})"


@dataclass
class Term:
    """One term of the enumeration sum: a full assignment and its probability."""

    query_value: str
    hidden: dict[str, str]
    factors: list[tuple[str, float]]  # (factor label, probability)
    product: float


@dataclass
class Result:
    query: str
    distribution: dict[str, float]  # normalized P(query | evidence)
    unnormalized: dict[str, float]  # sum of terms for each query value
    terms: list[Term]
    multiplications: int


class BayesNet:
    def __init__(self, nodes: list[Node]):
        self.nodes = {node.name: node for node in nodes}
        self.order = self._topological_order()
        self.validate()

    @classmethod
    def from_json(cls, path: str | Path) -> "BayesNet":
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)

        nodes = []
        for spec in raw["nodes"]:
            parents = list(spec.get("parents", []))
            cpt = {}
            for row in spec["cpt"]:
                given = row.get("given", {})
                if set(given) != set(parents):
                    raise ValueError(
                        f"{spec['name']}: a CPT row gives {sorted(given)}, "
                        f"but the parents are {sorted(parents)}"
                    )
                key = tuple(given[p] for p in parents)
                if key in cpt:
                    raise ValueError(f"{spec['name']}: duplicate CPT row for {given}")
                cpt[key] = row["probs"]
            nodes.append(
                Node(
                    name=spec["name"],
                    values=list(spec["values"]),
                    parents=parents,
                    cpt=cpt,
                    question=spec.get("question", ""),
                )
            )
        return cls(nodes)

    def _topological_order(self) -> list[str]:
        """Order the nodes so every parent comes before its children."""
        order: list[str] = []
        state: dict[str, str] = {}  # "visiting" or "done"

        def visit(name: str) -> None:
            if state.get(name) == "done":
                return
            if state.get(name) == "visiting":
                raise ValueError(f"the network has a cycle through {name}")
            if name not in self.nodes:
                raise ValueError(f"unknown parent: {name}")
            state[name] = "visiting"
            for parent in self.nodes[name].parents:
                visit(parent)
            state[name] = "done"
            order.append(name)

        for name in self.nodes:
            visit(name)
        return order

    def validate(self) -> None:
        """Check that every CPT has one complete row per parent combination."""
        problems = []
        for node in self.nodes.values():
            parent_values = [self.nodes[p].values for p in node.parents]
            expected = set(itertools.product(*parent_values))
            if set(node.cpt) != expected:
                missing = expected - set(node.cpt)
                extra = set(node.cpt) - expected
                if missing:
                    problems.append(f"{node.name}: missing rows for {sorted(missing)}")
                if extra:
                    problems.append(f"{node.name}: rows with unknown values {sorted(extra)}")
                continue
            for key, probs in node.cpt.items():
                where = f"{node.name} given {dict(zip(node.parents, key))}"
                if set(probs) != set(node.values):
                    problems.append(f"{where}: values should be {node.values}")
                elif abs(sum(probs.values()) - 1) > TOLERANCE:
                    problems.append(f"{where}: sums to {sum(probs.values()):.4f}, not 1")
        if problems:
            raise ValueError("Invalid network:\n  " + "\n  ".join(problems))

    def check_evidence(self, evidence: dict[str, str]) -> None:
        for name, value in evidence.items():
            if name not in self.nodes:
                raise KeyError(f"unknown variable: {name}")
            if value not in self.nodes[name].values:
                raise KeyError(f"{value!r} is not a value of {name}: {self.nodes[name].values}")

    def enumerate_ask(self, query: str, evidence: dict[str, str]) -> Result:
        """P(query | evidence) by enumeration, keeping every term of the sum."""
        self.check_evidence(evidence)
        if query not in self.nodes:
            raise KeyError(f"unknown variable: {query}")
        if query in evidence:
            raise ValueError(f"{query} is already observed")

        hidden = [n for n in self.order if n != query and n not in evidence]
        terms: list[Term] = []
        unnormalized: dict[str, float] = {}
        multiplications = 0

        for x in self.nodes[query].values:
            total = 0.0
            for combo in itertools.product(*(self.nodes[h].values for h in hidden)):
                hidden_values = dict(zip(hidden, combo))
                assignment = {**evidence, query: x, **hidden_values}
                factors = [
                    (self.nodes[n].label(assignment), self.nodes[n].prob(assignment[n], assignment))
                    for n in self.order
                ]
                product = 1.0
                for _, p in factors:
                    product *= p
                multiplications += len(factors) - 1
                terms.append(Term(x, hidden_values, factors, product))
                total += product
            unnormalized[x] = total

        z = sum(unnormalized.values())
        if z == 0:
            raise InconsistentEvidence("These readings have probability 0 under the model.")
        distribution = {x: p / z for x, p in unnormalized.items()}
        return Result(query, distribution, unnormalized, terms, multiplications)

    def posterior(self, query: str, evidence: dict[str, str]) -> dict[str, float]:
        return self.enumerate_ask(query, evidence).distribution
