from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeConfig:
    """Typed view of the runtime settings used by the app."""

    confidence_level: float
    window_size: int
    time_horizon_days: int
    num_monte_carlo_simulations: int
    run_backtest: bool
    backtest_monte_carlo_simulations: int
    random_seed: int
    parametric_distribution: str
    monte_carlo_covariance_model: str
    monte_carlo_distribution: str
    monte_carlo_t_df: float
    ewma_lambda: float
    plot_student_t_diagnostic: bool
    show_plots: bool
    save_plots: bool
    output_dir: str
    monte_carlo_mean_mode: str


def load_json(path: Path) -> dict:
    """Load a UTF-8 JSON file from disk."""
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_runtime_config(path: Path) -> RuntimeConfig:
    """Convert the raw runtime JSON into a typed config object."""
    payload = load_json(path)
    return RuntimeConfig(
        confidence_level=float(payload["confidence_level"]),
        window_size=int(payload["window_size"]),
        time_horizon_days=int(payload["time_horizon_days"]),
        num_monte_carlo_simulations=int(payload["num_monte_carlo_simulations"]),
        run_backtest=bool(payload["run_backtest"]),
        backtest_monte_carlo_simulations=int(payload["backtest_monte_carlo_simulations"]),
        random_seed=int(payload["random_seed"]),
        parametric_distribution=str(payload["parametric_distribution"]),
        monte_carlo_covariance_model=str(payload["monte_carlo_covariance_model"]),
        monte_carlo_distribution=str(payload["monte_carlo_distribution"]),
        monte_carlo_t_df=float(payload["monte_carlo_t_df"]),
        ewma_lambda=float(payload["ewma_lambda"]),
        plot_student_t_diagnostic=bool(payload["plot_student_t_diagnostic"]),
        show_plots=bool(payload["show_plots"]),
        save_plots=bool(payload["save_plots"]),
        output_dir=str(payload["output_dir"]),
        monte_carlo_mean_mode=str(payload["monte_carlo_mean_mode"]),
    )


def build_final_weights(portfolio_config: dict) -> dict[str, float]:
    """Turn the thesis weight inputs into one normalized weight map."""
    total_value = float(portfolio_config["total_portfolio_value_sek"])
    index_budget = float(portfolio_config["index_budget_sek"])
    other_budget = total_value - index_budget

    index_raw = portfolio_config["index_raw_scores"]
    other_raw = portfolio_config["other_weights_pct"]

    index_total = sum(index_raw.values())
    other_total = sum(other_raw.values())

    index_weights = {
        symbol: (score / index_total) * (index_budget / total_value)
        for symbol, score in index_raw.items()
    }
    other_weights = {
        symbol: (score / other_total) * (other_budget / total_value)
        for symbol, score in other_raw.items()
    }

    final_weights = {**index_weights, **other_weights}
    if abs(sum(final_weights.values()) - 1.0) > 1e-9:
        raise ValueError("Final thesis weights must sum to 1.0.")
    return final_weights
