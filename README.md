# Bond–ETF relative premium investigation

This repository contains a synthetic demonstration of bond-to-ETF flow mapping
and relative-premium collapse research. The notebook shows each step and its
plots. Reusable functions live in `hawkes_etf_demo/`, so the notebook stays short.

## Run the notebook

Use Python 3.12 or newer. From this repository's root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
jupyter lab hawkes_etf_rel_prem_demo.ipynb
```

Run the cells from top to bottom. The default seed is 42. Change `CONFIG` in
Cell 2 to try other settings. The notebook contains saved plots from the default
run, so its results are visible before execution.

## Code layout

| Module | Purpose |
| --- | --- |
| `config.py` | Default knobs, schema names, and typed accessors |
| `simulation.py` | Synthetic ETF, TRACE, and market-state data |
| `premise_audit.py` and `distribution_audit.py` | Reporting-lag, premium, and distribution checks |
| `flow_mapper.py` | Multi-timescale decaying flow states |
| `features.py` | Feature blocks and executable ETF-return targets |
| `walk_forward.py` and `models.py` | Purged splits and four-model comparison |
| `evaluation.py` | Performance, regime, and leakage diagnostics |
| `presentation.py` | Notebook logging and plot settings |

The modules can be imported without running the notebook. The simulation module
is the only source of synthetic observations. The other functions take data
frames and configuration as arguments.

## Data boundary

The current notebook generates three tables: `etf_events`, `trace_events`, and
`market_state`. Their required columns are defined in `config.py` and checked
by `validate_input_schemas`. Replace the simulation step with prepared tables
in those schemas to investigate real observations. The current feature code
computes the relative premium from ETF quotes and published NAV values. A
ready-made relative-premium series is **not yet wired in**; adding it would be
a separate behavioural change.

The example is a research demonstration. Its synthetic Sharpe ratios are not
evidence of a tradeable strategy.
