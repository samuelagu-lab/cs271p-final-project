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

`models/v1_starter.json` holds **starter values for testing the code only**. Before reporting results, every number should be set from cited fire-weather sources (for example the National Weather Service's red flag warning criteria), with the sources listed here. The risk-level cut-offs in `wildfire/cli.py` are starter values too.

## Project layout

```
wildfire/network.py   Bayesian network, validation, inference by enumeration
wildfire/cli.py       command-line agent
models/               network files (structure and probability tables)
tests/                unit tests, including hand-computed examples
```

## Roadmap

- [x] **v1:** fuel moisture and wind network, inference by enumeration, command-line agent with trace
- [ ] Set the probability tables from cited sources
- [ ] **v2:** add Season, a hidden Santa Ana event node and satellite greenness (NDVI) as a reading of fuel moisture; variable elimination; diagnostic queries
- [ ] **v3:** recommend the missing reading that would reduce uncertainty most
- [ ] Evaluation on historical fire days (CAL FIRE incidents confirmed with NASA FIRMS satellite detections) and ordinary days, with a sensitivity check
- [ ] **Stretch:** LLM agent with forecast, drought, satellite and network tools, plus a daily automated briefing
