# Bond–ETF flow and relative premium demo

This repository is a **standalone research demonstration**. It asks whether
recent corporate-bond and ETF trades help predict when a gap between two bond
ETFs will close through ETF price moves that a trader could capture.

The [notebook](hawkes_etf_rel_prem_demo.ipynb) is the place to start. It runs
the study on **synthetic data** and shows the results. Its functions live in
[`hawkes_etf_demo/`](hawkes_etf_demo/), so the notebook reads as a walkthrough.

## What the notebook does

1. **Generate a market example.** It creates 40 trading days of ETF trades and
   quotes, corporate-bond TRACE prints, and market-state observations.
2. **Check the premise.** It measures TRACE reporting delays and compares ETF
   price movement with apparent gap closure caused by delayed bond valuations.
   It also checks the shapes of the simulated data.
3. **Measure flow pressure.** It tracks recent buying and selling over three
   decay times: 30 seconds, 5 minutes, and 30 minutes. Bond prints enter this
   calculation at their public dissemination time.
4. **Build trade outcomes.** It makes features at each decision time and labels
   the later ETF pair return after a spread-cost hurdle.
5. **Compare four models.** A simple premium baseline, a market-state model,
   a model with fixed-window flow, and a model with decaying flow are tested on
   forward-moving train, validation, and test periods.
6. **Inspect the result.** It shows model scores, return estimates, regime
   breakdowns, and a deliberate lookahead example that uses bond execution
   times before the prints were public.

The “Hawkes” features here are fixed exponential decay filters. This demo does
not fit a full multivariate Hawkes process.

## Run it

Use Python 3.12 or newer. Run these commands from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab hawkes_etf_rel_prem_demo.ipynb
```

In Jupyter, run the cells from top to bottom. Cell 2 copies the default
settings into `CONFIG`. To try a different setting, add an override there, for
example:

```python
CONFIG["entry_threshold_bps"] = 10.0
```

The notebook also contains saved plots from the default run (seed 42). You can
read them without running the cells.

## What is in the repository

| Path | Role |
| --- | --- |
| [`hawkes_etf_rel_prem_demo.ipynb`](hawkes_etf_rel_prem_demo.ipynb) | Guided investigation and saved plots |
| [`config.py`](hawkes_etf_demo/config.py) | Defaults, input column names, and settings checks |
| [`simulation.py`](hawkes_etf_demo/simulation.py) | Synthetic input data |
| [`premise_audit.py`](hawkes_etf_demo/premise_audit.py) | Input checks, reporting lag, and premium decomposition |
| [`distribution_audit.py`](hawkes_etf_demo/distribution_audit.py) | Distribution checks and plots |
| [`flow_mapper.py`](hawkes_etf_demo/flow_mapper.py) | Decaying bond and ETF flow states |
| [`features.py`](hawkes_etf_demo/features.py) | Model features and ETF-return targets |
| [`walk_forward.py`](hawkes_etf_demo/walk_forward.py) | Time-ordered splits and overlap weights |
| [`models.py`](hawkes_etf_demo/models.py) | Four-model comparison and pipeline entry point |
| [`evaluation.py`](hawkes_etf_demo/evaluation.py) | Scores, regime views, and lookahead comparison |
| [`presentation.py`](hawkes_etf_demo/presentation.py) | Notebook logging and plot style |
| [`requirements.txt`](requirements.txt) | Python dependencies |
| [`FLOW_DECOMPOSITION_EXPERIMENT_SPEC.md`](FLOW_DECOMPOSITION_EXPERIMENT_SPEC.md) | Real-data experiment design for clustered ETF and bond trade flow across three horizons |
| [`ANCHOR_ADJUSTED_PREMIUM_EXPERIMENT_SPEC.md`](ANCHOR_ADJUSTED_PREMIUM_EXPERIMENT_SPEC.md) | Real-data experiment design for projecting each ETF premium on a liquid ETF anchor |

The main Python entry point is `run_demo_pipeline(etf, trace, market, config)`
in `models.py`. It returns the sampled observations, time splits, and model
predictions. The notebook calls the underlying functions separately so you can
inspect each stage.

## Using your prepared data

The current notebook generates three input tables. Their required columns are
defined in `config.py` and checked by `validate_input_schemas`:

| Table | Main contents |
| --- | --- |
| `etf_events` | Trade time, ETF, side, size, bid, ask, price, and NAV values |
| `trace_events` | Bond print execution and **public dissemination** times, side, size, and basket flags |
| `market_state` | Decision times, credit conditions, dispersion, and regime |

You can replace the simulation step with prepared tables in those schemas and
with the same column meanings. This path has not been tested on real data.
The current feature code then **calculates** relative premium from ETF quotes
and published NAVs. It does **not yet accept your ready-made relative premium
series** as an input. That connection needs a separate change to the feature
contract; supplying the three tables alone will not use the ready-made series.

## Scope of the results

This repo contains no real market data, broker connection, or live trading
engine. The synthetic example is designed to show the research workflow and
the effect of reporting-time leakage. Its model scores and Sharpe ratios are
not evidence that the strategy works on real data.
