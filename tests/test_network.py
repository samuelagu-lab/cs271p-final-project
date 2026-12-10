import json
import tempfile
import unittest
from pathlib import Path

from wildfire.network import BayesNet, InconsistentEvidence

MODEL = Path(__file__).resolve().parent.parent / "models" / "v1_starter.json"

# Rain -> WetGrass: small enough to check Bayes' rule by hand.
TOY = {
    "nodes": [
        {"name": "rain", "values": ["yes", "no"], "parents": [],
         "cpt": [{"given": {}, "probs": {"yes": 0.2, "no": 0.8}}]},
        {"name": "wet", "values": ["yes", "no"], "parents": ["rain"],
         "cpt": [{"given": {"rain": "yes"}, "probs": {"yes": 0.9, "no": 0.1}},
                 {"given": {"rain": "no"}, "probs": {"yes": 0.1, "no": 0.9}}]},
    ]
}


def load(raw: dict) -> BayesNet:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(raw, f)
    return BayesNet.from_json(f.name)


def copy(raw: dict) -> dict:
    return json.loads(json.dumps(raw))


class ToyNetworkTests(unittest.TestCase):
    def test_bayes_rule_by_hand(self):
        # P(rain | wet) = 0.2*0.9 / (0.2*0.9 + 0.8*0.1) = 0.18 / 0.26
        post = load(TOY).posterior("rain", {"wet": "yes"})
        self.assertAlmostEqual(post["yes"], 0.18 / 0.26)

    def test_cycle_is_rejected(self):
        bad = copy(TOY)
        bad["nodes"][0]["parents"] = ["wet"]
        bad["nodes"][0]["cpt"] = [
            {"given": {"wet": "yes"}, "probs": {"yes": 0.5, "no": 0.5}},
            {"given": {"wet": "no"}, "probs": {"yes": 0.5, "no": 0.5}},
        ]
        with self.assertRaises(ValueError):
            load(bad)

    def test_row_that_does_not_sum_to_one_is_rejected(self):
        bad = copy(TOY)
        bad["nodes"][1]["cpt"][0]["probs"]["yes"] = 0.5
        with self.assertRaises(ValueError):
            load(bad)

    def test_missing_row_is_rejected(self):
        bad = copy(TOY)
        bad["nodes"][1]["cpt"].pop()
        with self.assertRaises(ValueError):
            load(bad)

    def test_impossible_evidence_raises(self):
        never_wet = copy(TOY)
        for row in never_wet["nodes"][1]["cpt"]:
            row["probs"] = {"yes": 0.0, "no": 1.0}
        with self.assertRaises(InconsistentEvidence):
            load(never_wet).posterior("rain", {"wet": "yes"})


class WildfireV1Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.net = BayesNet.from_json(MODEL)

    def test_parents_come_before_children(self):
        order = self.net.order
        for name, node in self.net.nodes.items():
            for parent in node.parents:
                self.assertLess(order.index(parent), order.index(name))

    def test_matches_hand_formula_with_all_readings(self):
        # P(L | w, h, d, r) = sum_f P(f | d, r, h) * P(L | f, w)
        e = {"wind_speed": "high", "humidity": "low", "drought": "severe", "days_since_rain": ">30"}
        fuel, fire = self.net.nodes["fuel_moisture"], self.net.nodes["large_fire"]
        expected = sum(
            fuel.prob(f, {**e, "fuel_moisture": f}) * fire.prob("yes", {**e, "fuel_moisture": f})
            for f in fuel.values
        )
        self.assertAlmostEqual(self.net.posterior("large_fire", e)["yes"], expected)

    def test_dry_conditions_raise_risk(self):
        calm = {"wind_speed": "low", "humidity": "normal", "drought": "none", "days_since_rain": "<7"}
        harsh = {"wind_speed": "high", "humidity": "low", "drought": "severe", "days_since_rain": ">30"}
        p_calm = self.net.posterior("large_fire", calm)["yes"]
        p_harsh = self.net.posterior("large_fire", harsh)["yes"]
        self.assertGreater(p_harsh, 10 * p_calm)

    def test_explaining_away(self):
        # Given a large fire, low wind makes critically dry fuel MORE likely,
        # and high wind makes it LESS likely, because wind "explains" the fire.
        def p_crit(evidence):
            return self.net.posterior("fuel_moisture", evidence)["critically dry"]

        fire = {"large_fire": "yes"}
        self.assertGreater(p_crit({**fire, "wind_speed": "low"}), p_crit(fire))
        self.assertLess(p_crit({**fire, "wind_speed": "high"}), p_crit(fire))

    def test_wind_and_humidity_independent_in_v1(self):
        # In v1 they share no parent, so a humidity reading says nothing about wind.
        # (v2's Santa Ana node will change this.)
        prior = self.net.posterior("wind_speed", {})
        given_low = self.net.posterior("wind_speed", {"humidity": "low"})
        for value in prior:
            self.assertAlmostEqual(prior[value], given_low[value])

    def test_multiplication_count(self):
        # No readings: 5 hidden nodes with 3*2*3*3*3 = 162 combinations per query
        # value, 2 query values, 6 factors (5 multiplications) per term.
        result = self.net.enumerate_ask("large_fire", {})
        self.assertEqual(len(result.terms), 2 * 162)
        self.assertEqual(result.multiplications, 2 * 162 * 5)


if __name__ == "__main__":
    unittest.main()
