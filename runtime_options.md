# Runtime Options

`runtime.json` is standard JSON, so it cannot contain real comments.

Use this file as the reference for what each runtime setting means and which model choices are valid.

## Core settings

- `confidence_level`
  - Example: `0.99`
  - Thesis default: `0.99`

- `window_size`
  - Rolling estimation window in trading days.
  - Thesis default: `252`

- `time_horizon_days`
  - VaR horizon in days.
  - Thesis default: `1`

## Monte Carlo simulation counts

- `num_monte_carlo_simulations`
  - Simulation count for the one-shot VaR run printed in the terminal.
  - Good fast-dev values: `200`, `500`, `1000`
  - Good final-thesis values: `5000`, `10000`

- `backtest_monte_carlo_simulations`
  - Simulation count used inside the rolling backtest.
  - Good fast-dev values: `500`, `1000`, `2000`
  - Good final-thesis values: `10000`

## Backtesting

- `run_backtest`
  - `true` or `false`
  - If `true`, the full rolling backtest is run.

## Parametric VaR

- `parametric_distribution`
  - Allowed values:
    - `"normal"`
    - `"t"`
  - Thesis main benchmark: `"normal"`
  - Use `"t"` as a sensitivity analysis, not the default core benchmark.

## Monte Carlo covariance model

- `monte_carlo_covariance_model`
  - Allowed values:
    - `"sample"`
    - `"ewma"`
  - `"sample"` = rolling sample covariance
  - `"ewma"` = exponentially weighted covariance
  - Recommended thesis default: `"ewma"`

## Monte Carlo shock distribution

- `monte_carlo_distribution`
  - Allowed values:
    - `"normal"`
    - `"t"`
  - `"normal"` = multivariate normal shocks
  - `"t"` = heavier-tailed shocks built from the same covariance structure
  - Recommended thesis default: `"t"`

- `monte_carlo_t_df`
  - Degrees of freedom for Monte Carlo Student-t shocks.
  - Only used when `monte_carlo_distribution = "t"`.
  - Lower values = fatter tails.
  - Good practical values:
    - `5.0`
    - `6.0`
    - `8.0`

## EWMA settings

- `ewma_lambda`
  - Only used when `monte_carlo_covariance_model = "ewma"`.
  - Common values:
    - `0.94`
    - `0.97`
  - Current thesis default: `0.97`

## Monte Carlo mean handling

- `monte_carlo_mean_mode`
  - Allowed values:
    - `"historical_mean"`
    - `"zero"`
  - `"historical_mean"` = use rolling factor means
  - `"zero"` = no drift in simulated one-day shocks

## Plotting and outputs

- `plot_student_t_diagnostic`
  - `true` or `false`
  - Saves an extra Student-t parametric diagnostic plot.

- `show_plots`
  - `true` or `false`
  - If `true`, opens matplotlib windows.

- `save_plots`
  - `true` or `false`
  - If `true`, saves plots and CSV outputs.

- `output_dir`
  - Output folder for generated figures and CSV files.
