"""Compute root-node priors by counting how often each level occurred.

A prior is estimated as the fraction of past days (or weeks) at each level:

    P(X = x) = (count of x + k) / (total + k * number of levels)

where k is a small pseudocount (default 1) that keeps a level that never
appeared in the records from getting probability 0. Counting frequencies is
ordinary probability estimation; nothing here is a trained model.

Inputs are CSV files you download yourself:

  * NOAA daily station records, for days since rain (and, in v1, wind and
    humidity). Column names are flags, because NOAA's exports differ.
  * U.S. Drought Monitor county statistics, for the drought level.

Run `python -m wildfire.priors --help` for the options.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

RAIN_LEVELS = ["<7", "7-30", ">30"]
WIND_LEVELS = ["low", "moderate", "high"]
HUMIDITY_LEVELS = ["normal", "low"]
DROUGHT_LEVELS = ["none", "moderate", "severe"]
USDM_COLUMNS = ["D0", "D1", "D2", "D3", "D4"]

_NUMBER = re.compile(r"^\s*(-?\d+(?:\.\d+)?)")


def parse_number(text: str | None) -> float | None:
    """Read a number from a CSV cell. "T" (trace) counts as 0, blanks as missing.

    Trailing quality flags such as "0.05s" are ignored.
    """
    if text is None:
        return None
    text = text.strip()
    if text.upper() == "T":
        return 0.0
    match = _NUMBER.match(text)
    return float(match.group(1)) if match else None


def parse_date(text: str) -> dt.date:
    """Accept 2024-01-02, 2024-01-02T13:53:00 and 20240102."""
    text = text.strip()
    if re.fullmatch(r"\d{8}", text):
        return dt.date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return dt.date.fromisoformat(text[:10])


def read_csv(path: str | Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def require_columns(rows: list[dict[str, str]], columns: list[str], path: str) -> None:
    available = list(rows[0]) if rows else []
    missing = [c for c in columns if c not in available]
    if missing:
        raise SystemExit(f"{path}: no column {missing}. Columns are: {available}")


def daily_values(rows, date_col: str, value_col: str, combine) -> dict[dt.date, float]:
    """One value per date. Files with several rows per day are combined."""
    by_date: dict[dt.date, list[float]] = defaultdict(list)
    for row in rows:
        value = parse_number(row.get(value_col))
        if value is not None:
            by_date[parse_date(row[date_col])].append(value)
    return {day: combine(values) for day, values in by_date.items()}


def days_since_rain_levels(precip: dict[dt.date, float], threshold: float) -> dict[dt.date, str]:
    """Level of days since the last day with at least `threshold` precipitation.

    A day with missing data, and every day after it until the next rain,
    is left out, because its count is unknown.
    """
    levels = {}
    if not precip:
        return levels
    day, last = min(precip), max(precip)
    since: int | None = None  # unknown until the first rain in the record
    while day <= last:
        amount = precip.get(day)
        if amount is None:
            since = None
        elif amount >= threshold:
            since = 0
        elif since is not None:
            since += 1
        if since is not None:
            levels[day] = "<7" if since < 7 else ("7-30" if since <= 30 else ">30")
        day += dt.timedelta(days=1)
    return levels


def wind_levels(wind: dict[dt.date, float], low_below: float, high_from: float) -> dict[dt.date, str]:
    return {
        day: "low" if v < low_below else ("high" if v >= high_from else "moderate")
        for day, v in wind.items()
    }


def humidity_levels(humidity: dict[dt.date, float], low_at_or_below: float) -> dict[dt.date, str]:
    return {day: "low" if v <= low_at_or_below else "normal" for day, v in humidity.items()}


def drought_levels(rows, date_col: str, categorical: bool, area: float) -> dict[dt.date, str]:
    """Weekly county drought level from U.S. Drought Monitor area percentages.

    The level is the worst category covering at least `area` percent of the
    county: D2 or worse -> severe, D1 -> moderate, otherwise none (D0 is only
    "abnormally dry"). With categorical statistics, each column is the share
    in exactly that category, so the columns are first summed into
    "this category or worse".
    """
    levels = {}
    for row in rows:
        shares = [parse_number(row.get(c)) or 0.0 for c in USDM_COLUMNS]
        if categorical:
            shares = [sum(shares[i:]) for i in range(len(shares))]
        d1_or_worse, d2_or_worse = shares[1], shares[2]
        if d2_or_worse >= area:
            level = "severe"
        elif d1_or_worse >= area:
            level = "moderate"
        else:
            level = "none"
        levels[parse_date(row[date_col])] = level
    return levels


def frequencies(levels: dict[dt.date, str], values: list[str], years: tuple[int, int] | None,
                pseudocount: float) -> tuple[dict[str, float], Counter]:
    counts = Counter(
        level for day, level in levels.items()
        if years is None or years[0] <= day.year <= years[1]
    )
    total = sum(counts.values()) + pseudocount * len(values)
    if total == 0:
        raise SystemExit("No records fall in the chosen years.")
    probs = {v: round((counts[v] + pseudocount) / total, 6) for v in values}
    # Rounding can leave the row a hair off 1; put the remainder on the largest value.
    biggest = max(probs, key=probs.get)
    probs[biggest] = round(probs[biggest] + 1 - sum(probs.values()), 6)
    return probs, counts


def update_model(model: dict, priors: dict[str, dict[str, float]], note: str) -> dict:
    """Return a copy of a model file with the given root priors replaced."""
    model = json.loads(json.dumps(model))
    for node in model["nodes"]:
        if node["name"] not in priors:
            continue
        if node.get("parents"):
            raise SystemExit(f"{node['name']} has parents, so it has no prior to replace.")
        if set(node["values"]) != set(priors[node["name"]]):
            raise SystemExit(f"{node['name']}: model values {node['values']} do not match the computed levels.")
        node["cpt"] = [{"given": {}, "probs": priors[node["name"]]}]
    model["_priors_source"] = note
    return model


def parse_years(text: str | None) -> tuple[int, int] | None:
    if not text:
        return None
    start, _, end = text.partition("-")
    return int(start), int(end or start)


def main() -> None:
    p = argparse.ArgumentParser(description="Compute root-node priors from historical records.")
    p.add_argument("--years", help="years to count, e.g. 2001-2015 (keep your test days out)")
    p.add_argument("--pseudocount", type=float, default=1.0,
                   help="added to every level's count so none gets probability 0 (default 1)")

    noaa = p.add_argument_group("NOAA daily station records")
    noaa.add_argument("--noaa", help="CSV of daily station records")
    noaa.add_argument("--date-col", default="DATE")
    noaa.add_argument("--precip-col", default="PRCP")
    noaa.add_argument("--rain-threshold", type=float, default=0.01,
                      help="smallest amount that counts as rain, in the file's units (default 0.01, inches)")
    noaa.add_argument("--wind-col", help="daily wind speed column (v1 only)")
    noaa.add_argument("--wind-cutoffs", type=float, nargs=2, metavar=("LOW_BELOW", "HIGH_FROM"),
                      help="wind is low below the first value and high from the second; take these from your source")
    noaa.add_argument("--humidity-col", help="daily relative humidity column (v1 only)")
    noaa.add_argument("--humidity-cutoff", type=float,
                      help="humidity at or below this percent is low; take this from your source")

    usdm = p.add_argument_group("U.S. Drought Monitor county statistics")
    usdm.add_argument("--usdm", help="CSV of weekly county statistics (percent of area)")
    usdm.add_argument("--usdm-date-col", default="MapDate")
    usdm.add_argument("--usdm-categorical", action="store_true",
                      help="the file's D0-D4 columns are categorical, not cumulative")
    usdm.add_argument("--drought-area", type=float, default=50.0,
                      help="percent of the county a category must cover (default 50)")

    out = p.add_argument_group("output")
    out.add_argument("--model", help="model JSON whose root priors should be replaced")
    out.add_argument("--out", help="where to write the updated model (never overwrites --model)")
    args = p.parse_args()

    years = parse_years(args.years)
    priors: dict[str, dict[str, float]] = {}
    report = []

    if args.noaa:
        rows = read_csv(args.noaa)
        require_columns(rows, [args.date_col, args.precip_col], args.noaa)
        precip = daily_values(rows, args.date_col, args.precip_col, max)
        found = days_since_rain_levels(precip, args.rain_threshold)
        priors["days_since_rain"], counts = frequencies(found, RAIN_LEVELS, years, args.pseudocount)
        report.append(("days_since_rain", counts))

        if args.wind_col:
            if not args.wind_cutoffs:
                raise SystemExit("--wind-col needs --wind-cutoffs from your source.")
            require_columns(rows, [args.wind_col], args.noaa)
            wind = daily_values(rows, args.date_col, args.wind_col, lambda v: sum(v) / len(v))
            found = wind_levels(wind, *args.wind_cutoffs)
            priors["wind_speed"], counts = frequencies(found, WIND_LEVELS, years, args.pseudocount)
            report.append(("wind_speed", counts))

        if args.humidity_col:
            if args.humidity_cutoff is None:
                raise SystemExit("--humidity-col needs --humidity-cutoff from your source.")
            require_columns(rows, [args.humidity_col], args.noaa)
            humidity = daily_values(rows, args.date_col, args.humidity_col, lambda v: sum(v) / len(v))
            found = humidity_levels(humidity, args.humidity_cutoff)
            priors["humidity"], counts = frequencies(found, HUMIDITY_LEVELS, years, args.pseudocount)
            report.append(("humidity", counts))

    if args.usdm:
        rows = read_csv(args.usdm)
        require_columns(rows, [args.usdm_date_col] + USDM_COLUMNS, args.usdm)
        found = drought_levels(rows, args.usdm_date_col, args.usdm_categorical, args.drought_area)
        priors["drought"], counts = frequencies(found, DROUGHT_LEVELS, years, args.pseudocount)
        report.append(("drought", counts))

    if not priors:
        p.error("give --noaa and/or --usdm")

    span = f"{years[0]}-{years[1]}" if years else "all years"
    print(f"Priors from {span}, pseudocount {args.pseudocount:g}:\n")
    for name, counts in report:
        n = sum(counts.values())
        print(f"{name}  ({n} records)")
        for level, prob in priors[name].items():
            print(f"  {level:<10} count {counts[level]:>6}   P = {prob:.6f}")
        print()

    if args.model:
        if not args.out:
            raise SystemExit("--model needs --out, so the original file is kept.")
        if Path(args.out).resolve() == Path(args.model).resolve():
            raise SystemExit("--out must be a different file from --model.")
        with open(args.model, encoding="utf-8") as f:
            model = json.load(f)
        sources = ", ".join(str(s) for s in (args.noaa, args.usdm) if s)
        updated = update_model(model, priors, f"Root priors counted from {sources}, {span}.")
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(updated, f, indent=2)
            f.write("\n")
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
