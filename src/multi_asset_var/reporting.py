from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def apply_plot_style() -> None:
    """Apply the shared plot styling used by the thesis outputs."""
    plt.style.use("default")
    plt.rcParams.update(
        {
            "figure.figsize": (10, 6),
            "axes.grid": True,
            "grid.alpha": 0.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_loss_distribution(losses: pd.Series, var_value: float, cvar_value: float, title: str) -> plt.Figure:
    """Plot one model's loss distribution with VaR and CVaR markers."""
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(losses, bins=50, density=True, alpha=0.6, color="skyblue")
    ax.axvline(var_value, color="red", linestyle="--", label=f"VaR: SEK {var_value:,.0f}")
    ax.axvline(cvar_value, color="green", linestyle="--", label=f"CVaR: SEK {cvar_value:,.0f}")
    ax.set_title(title)
    ax.set_xlabel("Loss (SEK)")
    ax.set_ylabel("Density")
    ax.legend()
    return fig


def plot_backtest_overlay(backtest_results: pd.DataFrame) -> plt.Figure:
    """Overlay realized daily P&L with the three VaR series."""
    colors = {
        "Historical": "purple",
        "Parametric": "orange",
        "MonteCarlo": "green",
    }

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(
        backtest_results.index,
        backtest_results["ActualPnL"],
        color="steelblue",
        edgecolor="black",
        linewidth=0.1,
        label="Actual P&L",
    )

    for model in ("Historical", "Parametric", "MonteCarlo"):
        ax.plot(
            backtest_results.index,
            -backtest_results[f"{model}_VaR"],
            color=colors[model],
            linewidth=2,
            label=f"{model} VaR",
        )

    ax.set_title("Actual Daily P&L with VaR Overlay")
    ax.set_xlabel("Date")
    ax.set_ylabel("P&L (SEK)")
    ax.axhline(0.0, color="black", linewidth=1)
    ax.legend()
    return fig


def save_figure(fig: plt.Figure, path: Path) -> None:
    """Save a figure and create the parent folder if it does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
