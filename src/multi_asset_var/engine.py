from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from multi_asset_var.configuration import build_final_weights, load_json, load_runtime_config
from multi_asset_var.data_io import build_factor_matrix, load_thesis_bundle
from multi_asset_var.domain import build_thesis_portfolio
from multi_asset_var.reporting import apply_plot_style, plot_backtest_overlay, plot_loss_distribution, save_figure


@dataclass
class RiskResult:
    """Small container for the VaR number, CVaR number, and loss sample behind it."""

    var_value: float
    cvar_value: float
    losses: pd.Series


class ThesisVaRApp:
    """Top-level application that loads the thesis portfolio, runs risk models, and saves outputs."""

    def __init__(
        self,
        portfolio_config_path: Path,
        runtime_config_path: Path,
        data_root: Path,
        project_root: Path,
    ) -> None:
        self.project_root = project_root
        self.portfolio_config = load_json(portfolio_config_path)
        self.runtime_config = load_runtime_config(runtime_config_path)
        self.final_weights = build_final_weights(self.portfolio_config)

        self.bundle = load_thesis_bundle(data_root)
        self.factor_matrix = build_factor_matrix(self.bundle)
        self.portfolio = build_thesis_portfolio(self.bundle, self.portfolio_config, self.final_weights)
        self.target_portfolio_value = float(self.portfolio_config["total_portfolio_value_sek"])

    def _window_for_date(self, current_date: pd.Timestamp) -> pd.DataFrame:
        """Return the rolling factor window used to estimate one-day-ahead risk."""

        # A 252-day VaR window corresponds to 251 one-day factor moves.
        effective_window = self.runtime_config.window_size - 1
        window = self.factor_matrix.loc[:current_date].tail(effective_window)
        if len(window) < effective_window:
            raise ValueError("Not enough data for the rolling window.")
        return window

    def _ewma_covariance(self, window: pd.DataFrame) -> np.ndarray:
        """Estimate covariance with exponentially decaying weights."""

        returns = window.to_numpy(dtype=float)
        centered = returns - returns.mean(axis=0, keepdims=True)
        lam = self.runtime_config.ewma_lambda
        weights = np.array([(1.0 - lam) * (lam ** i) for i in range(len(centered) - 1, -1, -1)], dtype=float)
        weights /= weights.sum()
        covariance = np.zeros((centered.shape[1], centered.shape[1]), dtype=float)
        for weight, row in zip(weights, centered):
            covariance += weight * np.outer(row, row)
        return covariance

    def _covariance_matrix(self, window: pd.DataFrame, model: str) -> np.ndarray:
        """Select the configured covariance estimator and repair small numerical issues."""

        model_name = model.lower()
        if model_name == "sample":
            covariance = window.cov().values
        elif model_name == "ewma":
            covariance = self._ewma_covariance(window)
        else:
            raise ValueError(f"Unsupported covariance model: {model}")
        return self._stabilize_covariance(covariance)

    @staticmethod
    def _stabilize_covariance(covariance: np.ndarray, floor: float = 1e-10) -> np.ndarray:
        """Project the matrix back to a symmetric positive semi-definite form."""

        symmetric = 0.5 * (covariance + covariance.T)
        eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
        clipped = np.clip(eigenvalues, floor, None)
        repaired = eigenvectors @ np.diag(clipped) @ eigenvectors.T
        return 0.5 * (repaired + repaired.T)

    def _historical_var(self, current_date: pd.Timestamp, window: pd.DataFrame) -> RiskResult:
        """Replay observed factor shocks from the window and revalue the normalized portfolio."""

        losses = pd.Series(
            [
                -self.portfolio.normalized_scenario_pnl(current_date, shock, self.target_portfolio_value)
                for _, shock in window.iterrows()
            ],
            index=window.index,
            dtype=float,
        )
        var_value = float(np.percentile(losses, self.runtime_config.confidence_level * 100.0))
        cvar_value = float(losses[losses >= var_value].mean())
        return RiskResult(var_value, cvar_value, losses)

    def _parametric_var(self, current_date: pd.Timestamp, window: pd.DataFrame, distribution: str) -> RiskResult:
        """Use analytical sensitivities with the thesis parametric covariance setup."""

        factor_names = list(window.columns)
        covariance = pd.DataFrame(
            # The thesis benchmark keeps Parametric VaR on the plain sample covariance matrix.
            self._covariance_matrix(window, "sample"),
            index=window.columns,
            columns=window.columns,
        )
        sensitivities = self.portfolio.analytical_sensitivities(
            current_date,
            factor_names,
            target_value=self.target_portfolio_value,
        ).reindex(factor_names)
        portfolio_sigma = float(np.sqrt(sensitivities.T @ covariance.values @ sensitivities))

        if distribution.lower() == "normal":
            z = float(stats.norm.ppf(self.runtime_config.confidence_level))
            var_value = z * portfolio_sigma
            cvar_value = (stats.norm.pdf(z) / (1.0 - self.runtime_config.confidence_level)) * portfolio_sigma
        elif distribution.lower() == "t":
            proxy_losses = pd.Series(
                [
                    -self.portfolio.normalized_scenario_pnl(current_date, shock, self.target_portfolio_value)
                    for _, shock in window.iterrows()
                ],
                index=window.index,
                dtype=float,
            )
            kurtosis = float(stats.kurtosis(proxy_losses, fisher=True, bias=False))
            df = float("inf") if kurtosis <= 0.0 else max(2.1, 6.0 / kurtosis + 4.0)
            t_value = float(stats.t.ppf(self.runtime_config.confidence_level, df))
            scale = portfolio_sigma if not np.isfinite(df) else portfolio_sigma * np.sqrt((df - 2.0) / df)
            var_value = t_value * scale
            cvar_multiplier = ((df + t_value * t_value) / (df - 1.0)) * stats.t.pdf(t_value, df) / (
                1.0 - self.runtime_config.confidence_level
            )
            cvar_value = float(cvar_multiplier * scale)
        else:
            raise ValueError("Unsupported parametric distribution.")

        # This synthetic loss sample is only used for the histogram plot.
        rng = np.random.default_rng(self.runtime_config.random_seed)
        losses = pd.Series(rng.normal(0.0, portfolio_sigma, size=5000), dtype=float)
        return RiskResult(float(var_value), float(cvar_value), losses)

    def _monte_carlo_var(self, current_date: pd.Timestamp, window: pd.DataFrame, num_simulations: int | None = None) -> RiskResult:
        """Simulate correlated factor shocks and reprice the normalized thesis portfolio."""

        covariance = self._covariance_matrix(window, self.runtime_config.monte_carlo_covariance_model)
        mean = window.mean().values if self.runtime_config.monte_carlo_mean_mode == "historical_mean" else np.zeros(window.shape[1])
        simulation_count = num_simulations or self.runtime_config.num_monte_carlo_simulations

        rng = np.random.default_rng(self.runtime_config.random_seed)
        if self.runtime_config.monte_carlo_distribution.lower() == "normal":
            shocks = rng.multivariate_normal(
                mean=mean,
                cov=covariance,
                size=simulation_count,
                method="cholesky",
            )
        elif self.runtime_config.monte_carlo_distribution.lower() == "t":
            df = self.runtime_config.monte_carlo_t_df
            normal_draws = rng.multivariate_normal(
                mean=np.zeros(len(mean)),
                cov=covariance,
                size=simulation_count,
                method="cholesky",
            )
            chi2_draws = rng.chisquare(df, size=simulation_count)
            # Rescale Gaussian draws to obtain multivariate Student-t shocks.
            scales = np.sqrt(df / chi2_draws).reshape(-1, 1)
            shocks = mean + normal_draws * scales
        else:
            raise ValueError(
                f"Unsupported Monte Carlo distribution: {self.runtime_config.monte_carlo_distribution}"
            )
        shock_frame = pd.DataFrame(shocks, columns=window.columns)
        losses = pd.Series(
            -self.portfolio.normalized_scenario_pnls(current_date, shock_frame, self.target_portfolio_value),
            dtype=float,
        )
        var_value = float(np.percentile(losses, self.runtime_config.confidence_level * 100.0))
        cvar_value = float(losses[losses >= var_value].mean())
        return RiskResult(var_value, cvar_value, losses)

    def _run_backtest(self) -> pd.DataFrame:
        """Roll one day at a time, forecast VaR, and compare it with next-day realized P&L."""

        dates = list(self.bundle.sample_dates)
        rows: list[dict] = []

        for next_index in range(self.runtime_config.window_size, len(dates)):
            current_date = dates[next_index - 1]
            next_date = dates[next_index]
            window = self._window_for_date(current_date)

            # Each VaR forecast is formed at t and evaluated against the realized P&L from t to t+1.
            hist = self._historical_var(current_date, window)
            para = self._parametric_var(current_date, window, self.runtime_config.parametric_distribution)
            mc = self._monte_carlo_var(
                current_date,
                window,
                num_simulations=self.runtime_config.backtest_monte_carlo_simulations,
            )
            actual_pnl = self.portfolio.normalized_realized_pnl(
                current_date,
                next_date,
                self.target_portfolio_value,
            )

            rows.append(
                {
                    "Date": next_date,
                    "ActualPnL": actual_pnl,
                    "Historical_VaR": hist.var_value,
                    "Parametric_VaR": para.var_value,
                    "MonteCarlo_VaR": mc.var_value,
                }
            )

        return pd.DataFrame(rows).set_index("Date")

    def run(self) -> None:
        """Run the current-date report and, if enabled, the rolling thesis backtest."""

        apply_plot_style()
        # The last sample date is reserved for realized t-to-(t+1) backtesting, so we report on the penultimate date.
        latest_date = self.bundle.sample_dates[-2]
        window = self._window_for_date(latest_date)

        historical = self._historical_var(latest_date, window)
        parametric = self._parametric_var(latest_date, window, self.runtime_config.parametric_distribution)
        monte_carlo = self._monte_carlo_var(latest_date, window)

        print("\nPortfolio allocations:")
        print(self.portfolio.allocations_table().to_string(index=False))
        print(f"\nCurrent thesis date: {latest_date:%Y-%m-%d}")
        print(f"Normalized thesis portfolio value: SEK {self.target_portfolio_value:,.2f}")
        print(f"Raw mark-to-market before normalization: SEK {self.portfolio.current_value(latest_date):,.2f}")
        print(
            "Monte Carlo setup: "
            f"{self.runtime_config.monte_carlo_distribution} shocks with "
            f"{self.runtime_config.monte_carlo_covariance_model} covariance"
        )
        print("\nVaR estimates (99% confidence, 1-day horizon):")
        print(f"Historical : SEK {historical.var_value:,.2f}")
        print(f"Parametric : SEK {parametric.var_value:,.2f}")
        print(f"MonteCarlo : SEK {monte_carlo.var_value:,.2f}")
        print("\nCVaR estimates (99% confidence, 1-day horizon):")
        print(f"Historical : SEK {historical.cvar_value:,.2f}")
        print(f"Parametric : SEK {parametric.cvar_value:,.2f}")
        print(f"MonteCarlo : SEK {monte_carlo.cvar_value:,.2f}")

        output_dir = self.project_root / self.runtime_config.output_dir
        if self.runtime_config.save_plots:
            save_figure(
                plot_loss_distribution(
                    historical.losses,
                    historical.var_value,
                    historical.cvar_value,
                    "Historical loss distribution with 99% VaR and CVaR",
                ),
                output_dir / "historical.png",
            )
            save_figure(
                plot_loss_distribution(
                    parametric.losses,
                    parametric.var_value,
                    parametric.cvar_value,
                    "Parametric loss distribution with 99% VaR and CVaR",
                ),
                output_dir / "parametric.png",
            )
            if self.runtime_config.plot_student_t_diagnostic:
                student_t = self._parametric_var(latest_date, window, "t")
                save_figure(
                    plot_loss_distribution(
                        student_t.losses,
                        student_t.var_value,
                        student_t.cvar_value,
                        "Parametric t-distribution diagnostic",
                    ),
                    output_dir / "parametric_t.png",
                )
            save_figure(
                plot_loss_distribution(
                    monte_carlo.losses,
                    monte_carlo.var_value,
                    monte_carlo.cvar_value,
                    "Monte Carlo loss distribution with 99% VaR and CVaR",
                ),
                output_dir / "monte_carlo.png",
            )

        if self.runtime_config.run_backtest:
            backtest_results = self._run_backtest()
            breaches = pd.DataFrame(
                {
                    "Historical": backtest_results["ActualPnL"] < -backtest_results["Historical_VaR"],
                    "Parametric": backtest_results["ActualPnL"] < -backtest_results["Parametric_VaR"],
                    "MonteCarlo": backtest_results["ActualPnL"] < -backtest_results["MonteCarlo_VaR"],
                },
                index=backtest_results.index,
            )
            summary = pd.DataFrame(
                {
                    "Breach Count": breaches.sum(),
                    "Breach Ratio": breaches.mean(),
                    "Expected Breaches": (1.0 - self.runtime_config.confidence_level) * len(backtest_results),
                }
            )
            print("\nBacktesting summary:")
            print(summary.to_string())

            if self.runtime_config.save_plots:
                save_figure(plot_backtest_overlay(backtest_results), output_dir / "backtesting.png")
                backtest_results.to_csv(output_dir / "backtest_results.csv")
                summary.to_csv(output_dir / "backtest_summary.csv")
        else:
            print(
                "\nBacktesting is disabled in runtime.json. "
                "Set run_backtest to true when you want the full rolling thesis backtest."
            )

        if self.runtime_config.show_plots:
            import matplotlib.pyplot as plt

            plt.show()
