# Package Layout

This package contains the live thesis-only implementation.

Current modules:

- `configuration.py`: JSON config loading and weight construction
- `data_io.py`: thesis data loading and factor matrix construction
- `pricing.py`: Black-Scholes, Bachelier, and bond pricing helpers
- `domain.py`: thesis positions and portfolio aggregation
- `engine.py`: VaR engines, rolling backtest, and app runner
- `reporting.py`: plotting and output helpers
