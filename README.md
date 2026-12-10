# Bayesian Wildfire Risk Agent

CS 271P final project (Fall 2026). An agent that estimates the daily risk of a large wildfire near Irvine, California, from weather and fuel readings, and explains which conditions drive that risk.

The agent repeats a perceive, update, act loop:

1. **Perceive.** It takes the day's readings: wind speed, humidity, drought level, days since rain. Any reading can be missing.
2. **Update.** It runs inference in a Bayesian network to get P(large fire) and the probability of each hidden cause.
3. **Act.** It reports a risk level (low, moderate, high, extreme) and how much each reading moved the risk.

## Run it

Python 3.9 or newer, standard library only.

```bash
python -m wildfire                                    # interactive agent
python -m wildfire --set wind_speed=high --set humidity=low --trace
python -m unittest discover tests
```

`--set` runs once with the readings you give and exits. `--trace` prints every term of the enumeration sum, so the result can be checked by hand. In the interactive agent, type `s` to set a reading, `u` to unset one, `t` to toggle the trace, `r` to reset and `q` to quit.

## The v1 network

```
drought ─────────┐
days_since_rain ─┼──> fuel_moisture (hidden) ──┐
humidity ────────┘                              ├──> large_fire
wind_speed ─────────────────────────────────────┘
```

The joint distribution is the product of one table per node given its parents. `wildfire/network.py` answers queries by enumeration: it sums that product over every combination of the hidden variables, then normalizes. With all four readings set, that sum is

```
P(L | w, h, d, r) = sum over f of P(f | d, r, h) * P(L | f, w)
```

The tests check this formula by hand, and also check **explaining away**: given a large fire, learning the wind was low makes critically dry fuel more likely.

## Model files

A model is a JSON file in `models/`. Each node lists its values, its parents and one CPT row per combination of parent values. The loader checks that every row is present and sums to 1, and that the network has no cycles.

### Computing the priors

Only root nodes have priors. `wildfire/priors.py` estimates each one as the fraction of past days (or weeks) at each level, with a pseudocount of 1 so a level that never appeared doesn't get probability 0. Count only years before your test days.

```bash
python -m wildfire.priors --years 2001-2015 \
    --noaa data/noaa_daily.csv \
    --usdm data/usdm_orange_county.csv \
    --model models/v1_starter.json --out models/v1_counted.json
```

- `--noaa`: a NOAA daily station CSV, for example the daily summaries for a station near Irvine. Days since rain uses the `DATE` and `PRCP` columns by default (`--date-col`, `--precip-col` to change them). "T" (trace) counts as no rain.
- `--usdm`: U.S. Drought Monitor weekly statistics for Orange County (FIPS 06059), as percent of area. The level is the worst category covering at least 50% of the county: D2 or worse is severe, D1 is moderate. Add `--usdm-categorical` if the D0–D4 columns are not cumulative.
- v1 only: `--wind-col` and `--humidity-col` add the wind and humidity priors. They require `--wind-cutoffs` and `--humidity-cutoff`, which should come from your cited source.

The script prints the counts behind every probability, and `--out` writes a copy of the model with those priors filled in.

`models/v1_starter.json` holds **starter values for testing the code only**. Before reporting results, every number should be set from cited fire-weather sources (for example the National Weather Service's red flag warning criteria), with the sources listed here. The risk-level cut-offs in `wildfire/cli.py` are starter values too.

## Project layout

```
wildfire/network.py   Bayesian network, validation, inference by enumeration
wildfire/cli.py       command-line agent
wildfire/priors.py    root priors counted from NOAA and Drought Monitor records
models/               network files (structure and probability tables)
tests/                unit tests, including hand-computed examples
notebooks/            how_the_model_works.ipynb: the model explained step by step, with charts
```

## Roadmap

- [x] **v1:** fuel moisture and wind network, inference by enumeration, command-line agent with trace
- [ ] Download NOAA and Drought Monitor records and run `wildfire.priors`
- [ ] Set the other probability tables from cited sources
- [ ] **v2:** add Season, a hidden Santa Ana event node and satellite greenness (NDVI) as a reading of fuel moisture; variable elimination; diagnostic queries
- [ ] **v3:** recommend the missing reading that would reduce uncertainty most
- [ ] Evaluation on historical fire days (CAL FIRE incidents confirmed with NASA FIRMS satellite detections) and ordinary days, with a sensitivity check
- [ ] **Stretch:** LLM agent with forecast, drought, satellite and network tools, plus a daily automated briefing
