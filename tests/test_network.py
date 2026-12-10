import json
import tempfile
import unittest
from pathlib import Path

from geoguesser.network import InconsistentEvidence, NaiveBayesModel

STARTER = Path(__file__).resolve().parent.parent / "data" / "starter_countries.json"

# Two countries, one clue: small enough to check by hand.
TOY = {
    "countries": ["A", "B"],
    "prior": {"A": 0.5, "B": 0.5},
    "clues": {
        "lines": {
            "question": "Line color?",
            "values": ["yellow", "white"],
            "cpt": {
                "A": {"yellow": 0.9, "white": 0.1},
                "B": {"yellow": 0.2, "white": 0.8},
            },
        }
    },
}


def load(raw: dict) -> NaiveBayesModel:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump(raw, f)
    return NaiveBayesModel.from_json(f.name)


class NaiveBayesTests(unittest.TestCase):
    def test_starter_data_is_valid(self):
        NaiveBayesModel.from_json(STARTER)

    def test_no_evidence_returns_prior(self):
        model = NaiveBayesModel.from_json(STARTER)
        for p in model.posterior({}).values():
            self.assertAlmostEqual(p, 1 / len(model.countries))

    def test_hand_computed_example(self):
        # Unnormalized: A = 0.5 * 0.9 = 0.45, B = 0.5 * 0.2 = 0.10
        # alpha = 1 / 0.55, so P(A | yellow) = 0.45 / 0.55
        post = load(TOY).posterior({"lines": "yellow"})
        self.assertAlmostEqual(post["A"], 0.45 / 0.55)
        self.assertAlmostEqual(post["B"], 0.10 / 0.55)

    def test_posterior_sums_to_one(self):
        model = NaiveBayesModel.from_json(STARTER)
        post = model.posterior({"driving_side": "left", "center_line": "white"})
        self.assertAlmostEqual(sum(post.values()), 1.0)

    def test_left_side_rules_out_right_side_countries(self):
        model = NaiveBayesModel.from_json(STARTER)
        post = model.posterior({"driving_side": "left"})
        self.assertEqual(post["United States"], 0.0)
        self.assertGreater(post["Japan"], 0.0)

    def test_impossible_evidence_raises(self):
        # Neither country ever has white lines, so seeing white rules out both.
        always_yellow = json.loads(json.dumps(TOY))
        for row in always_yellow["clues"]["lines"]["cpt"].values():
            row.update({"yellow": 1.0, "white": 0.0})
        with self.assertRaises(InconsistentEvidence):
            load(always_yellow).posterior({"lines": "white"})

    def test_invalid_row_is_rejected(self):
        bad = json.loads(json.dumps(TOY))
        bad["clues"]["lines"]["cpt"]["A"]["yellow"] = 0.5  # row now sums to 0.6
        with self.assertRaises(ValueError):
            load(bad)


if __name__ == "__main__":
    unittest.main()
