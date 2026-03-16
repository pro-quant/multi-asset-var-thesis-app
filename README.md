# Multi-Asset VaR Thesis Application

This repository contains the Python application used for the thesis-specific
multi-asset Value-at-Risk study. It implements Historical Simulation,
Parametric VaR, and Monte Carlo VaR for a fixed portfolio containing equities,
bonds, swaps, options, and a swaption.

## Repository Layout

- `main.py`: application entrypoint
- `portfolio.json`: portfolio weights, instrument definitions, and total value
- `runtime.json`: model settings, simulation counts, and plotting controls
- `runtime_options.md`: explanation of the available runtime settings
- `src/multi_asset_var/`: Python package implementing data loading, pricing, risk engines, and reporting
- `data/thesis_bundle/`: thesis-ready dataset bundle
- `reports/generated/`: saved plots and CSV outputs from the current run

## Run

```powershell
pip install -r requirements.txt
python main.py
```

## User Controls

The intended user-facing controls are:

- `portfolio.json`
- `runtime.json`
- `runtime_options.md`

These files let users adjust portfolio weights, portfolio size, model settings,
simulation counts, and plotting behavior without editing the application code.

## Default Thesis Setup

The current default configuration uses:

- `99%` confidence level
- `252`-day rolling window
- `1`-day VaR horizon
- `10,000` Monte Carlo scenarios for the one-shot run
- `10,000` Monte Carlo scenarios inside the rolling backtest
- normal Parametric VaR
- EWMA covariance and Student-t shocks for Monte Carlo

## Note On Data

Some datasets in this repository may be derived from external market-data
sources. Redistribution should be checked against the relevant data-access
terms before public release.
