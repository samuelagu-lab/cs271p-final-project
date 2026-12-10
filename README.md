# Bayesian Country Guesser

CS 271P final project (Fall 2026). An agent that guesses which country a Google Street View scene is in, from clues a person reports: the side of the road cars drive on, the alphabet on signs, road-line colors, and so on.

The agent repeats a perceive, update, act loop:

1. **Perceive.** The user reports one clue.
2. **Update.** The agent runs Bayesian-network inference to get a new probability for every country.
3. **Act.** It shows the most likely countries and commits to a guess once one passes 80%.

## Run it

Python 3.9 or newer, standard library only.

```bash
python -m geoguesser            # interactive agent
python -m geoguesser --trace    # also print every Bayes'-rule step
python -m unittest discover tests
```

In the agent, type `c` to report a clue, `t` to turn the step-by-step trace on or off, `r` to reset, and `q` to quit.

## How v1 works

v1 is a naive Bayes network: Country is the parent of every clue. The posterior is

```
P(Country | e1..en) = alpha * P(Country) * product of P(e_i | Country)
```

`geoguesser/network.py` computes this one step at a time and keeps every intermediate number. The `--trace` table shows the prior, each likelihood, the unnormalized product, alpha and the posterior for every country, so the calculation can be checked by hand.

## Data

Each model is a JSON file with a list of countries, an optional prior (uniform if left out) and one conditional probability table per clue. `cpt[country][value]` is P(clue = value | Country = country), and each row must sum to 1. The loader checks this.

`data/starter_countries.json` holds 6 countries and 3 clues with **starter values for testing the code only**. Before reporting results, every number should be checked against a cited source and the sources listed here.

## Project layout

```
geoguesser/network.py   naive Bayes model and inference
geoguesser/cli.py       command-line agent loop
data/                   model files (countries, clues, probability tables)
tests/                  unit tests, including a hand-computed example
```

## Roadmap

- [x] **v1:** naive Bayes, Bayes' rule, command-line agent
- [ ] Expand the data to about 30 countries and 8 clue types, with sources
- [ ] **v2:** hidden Climate and Language nodes, variable elimination, noisy observation nodes
- [ ] **v3:** recommend the next clue by expected entropy reduction
- [ ] **Stretch:** extract clues from a screenshot with a vision-capable LLM
- [ ] Evaluation on 40 hand-picked Street View locations
