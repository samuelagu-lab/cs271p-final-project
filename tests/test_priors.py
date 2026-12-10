import datetime as dt
import unittest

from wildfire.priors import (
    days_since_rain_levels,
    drought_levels,
    frequencies,
    humidity_levels,
    parse_date,
    parse_number,
    update_model,
    wind_levels,
)


def day(n: int) -> dt.date:
    return dt.date(2010, 1, 1) + dt.timedelta(days=n)


class ParsingTests(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(parse_number("0.25"), 0.25)
        self.assertEqual(parse_number("T"), 0.0)  # trace
        self.assertEqual(parse_number("0.05s"), 0.05)  # quality flag
        self.assertIsNone(parse_number(""))
        self.assertIsNone(parse_number("M"))

    def test_dates(self):
        self.assertEqual(parse_date("2024-01-02"), dt.date(2024, 1, 2))
        self.assertEqual(parse_date("2024-01-02T13:53:00"), dt.date(2024, 1, 2))
        self.assertEqual(parse_date("20240102"), dt.date(2024, 1, 2))


class DaysSinceRainTests(unittest.TestCase):
    def test_counts_from_last_rain(self):
        precip = {day(i): 0.0 for i in range(40)}
        precip[day(0)] = 0.5
        levels = days_since_rain_levels(precip, threshold=0.01)
        self.assertEqual(levels[day(0)], "<7")  # rained that day
        self.assertEqual(levels[day(6)], "<7")
        self.assertEqual(levels[day(7)], "7-30")
        self.assertEqual(levels[day(30)], "7-30")
        self.assertEqual(levels[day(31)], ">30")

    def test_unknown_before_first_rain_and_after_missing_day(self):
        precip = {day(0): 0.0, day(1): 0.3, day(2): 0.0, day(4): 0.0, day(5): 0.2}
        levels = days_since_rain_levels(precip, threshold=0.01)
        self.assertNotIn(day(0), levels)  # no rain seen yet
        self.assertIn(day(2), levels)
        self.assertNotIn(day(3), levels)  # missing record
        self.assertNotIn(day(4), levels)  # count unknown after the gap
        self.assertEqual(levels[day(5)], "<7")

    def test_trace_is_not_rain(self):
        precip = {day(0): 0.5, day(1): 0.0}
        self.assertEqual(days_since_rain_levels(precip, 0.01)[day(1)], "<7")


class LevelTests(unittest.TestCase):
    def test_wind_and_humidity_cutoffs(self):
        wind = wind_levels({day(0): 5, day(1): 15, day(2): 25}, low_below=10, high_from=25)
        self.assertEqual([wind[day(i)] for i in range(3)], ["low", "moderate", "high"])
        humidity = humidity_levels({day(0): 15, day(1): 40}, low_at_or_below=15)
        self.assertEqual(humidity[day(0)], "low")
        self.assertEqual(humidity[day(1)], "normal")

    def test_drought_cumulative(self):
        rows = [
            {"MapDate": "20100105", "D0": "90", "D1": "60", "D2": "10", "D3": "0", "D4": "0"},
            {"MapDate": "20100112", "D0": "100", "D1": "100", "D2": "70", "D3": "20", "D4": "0"},
            {"MapDate": "20100119", "D0": "80", "D1": "20", "D2": "0", "D3": "0", "D4": "0"},
        ]
        levels = drought_levels(rows, "MapDate", categorical=False, area=50)
        self.assertEqual(
            [levels[dt.date(2010, 1, d)] for d in (5, 12, 19)], ["moderate", "severe", "none"]
        )

    def test_drought_categorical_is_summed(self):
        # 30% exactly D1 + 25% exactly D2 = 55% at D1 or worse, 25% at D2 or worse
        rows = [{"MapDate": "20100105", "D0": "20", "D1": "30", "D2": "25", "D3": "0", "D4": "0"}]
        levels = drought_levels(rows, "MapDate", categorical=True, area=50)
        self.assertEqual(levels[dt.date(2010, 1, 5)], "moderate")


class FrequencyTests(unittest.TestCase):
    def test_counts_with_pseudocount_and_years(self):
        levels = {dt.date(2010, 1, i): "low" for i in range(1, 8)}
        levels.update({dt.date(2010, 2, i): "high" for i in range(1, 4)})
        levels[dt.date(2020, 1, 1)] = "high"  # outside the years, ignored
        probs, counts = frequencies(levels, ["low", "moderate", "high"], (2010, 2010), 1)
        self.assertEqual(counts["low"], 7)
        self.assertEqual(counts["high"], 3)
        # (7+1)/13, (0+1)/13, (3+1)/13
        self.assertAlmostEqual(probs["low"], 8 / 13, places=3)
        self.assertAlmostEqual(probs["moderate"], 1 / 13, places=3)
        self.assertAlmostEqual(sum(probs.values()), 1.0, places=6)

    def test_update_model_replaces_only_named_roots(self):
        model = {"nodes": [
            {"name": "drought", "values": ["none", "moderate", "severe"], "parents": [],
             "cpt": [{"given": {}, "probs": {"none": 0.4, "moderate": 0.35, "severe": 0.25}}]},
            {"name": "wind_speed", "values": ["low", "moderate", "high"], "parents": [],
             "cpt": [{"given": {}, "probs": {"low": 0.6, "moderate": 0.3, "high": 0.1}}]},
        ]}
        new = update_model(model, {"drought": {"none": 0.5, "moderate": 0.3, "severe": 0.2}}, "test")
        self.assertEqual(new["nodes"][0]["cpt"][0]["probs"]["none"], 0.5)
        self.assertEqual(new["nodes"][1]["cpt"][0]["probs"]["low"], 0.6)  # untouched
        self.assertEqual(model["nodes"][0]["cpt"][0]["probs"]["none"], 0.4)  # original kept


if __name__ == "__main__":
    unittest.main()
