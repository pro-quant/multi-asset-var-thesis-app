from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class ThesisDataBundle:
    """Container for the aligned thesis datasets used across the app."""

    sample_dates: pd.DatetimeIndex
    equities: dict[str, pd.Series]
    usdsek: pd.Series
    ust10: pd.DataFrame
    usd1y_irs: pd.DataFrame
    aapl_option: pd.DataFrame
    volv_option: pd.DataFrame
    swaption: pd.DataFrame


def _read_csv(path: Path) -> pd.DataFrame:
    """Read one thesis CSV and standardize the date index."""
    frame = pd.read_csv(path)
    frame["Date"] = pd.to_datetime(frame["Date"])
    return frame.set_index("Date").sort_index()


def load_thesis_bundle(data_root: Path) -> ThesisDataBundle:
    """Load the full thesis dataset bundle on the shared sample calendar."""
    calendar = _read_csv(data_root / "sample_calendar.csv")
    sample_dates = pd.DatetimeIndex(calendar.index)

    equities: dict[str, pd.Series] = {}
    for csv_path in sorted((data_root / "equities").glob("*.csv")):
        frame = _read_csv(csv_path)
        equities[csv_path.stem] = frame["Adj_Close"].astype(float).reindex(sample_dates)

    usdsek = _read_csv(data_root / "fx" / "USDSEK.csv")["Spot"].astype(float).reindex(sample_dates)
    ust10 = _read_csv(data_root / "rates" / "UST10_yield.csv").reindex(sample_dates)
    usd1y_irs = _read_csv(data_root / "rates" / "USD1Y_IRS.csv").reindex(sample_dates)
    aapl_option = _read_csv(data_root / "options" / "AAPL_235P_OTC_European_synthetic.csv").reindex(sample_dates)
    volv_option = _read_csv(data_root / "options" / "VOLV_330C_OTC_European_synthetic.csv").reindex(sample_dates)
    swaption = _read_csv(data_root / "swaptions" / "SEK_1Yx5Y_payer_swaption_synthetic.csv").reindex(sample_dates)

    return ThesisDataBundle(
        sample_dates=sample_dates,
        equities=equities,
        usdsek=usdsek,
        ust10=ust10,
        usd1y_irs=usd1y_irs,
        aapl_option=aapl_option,
        volv_option=volv_option,
        swaption=swaption,
    )


def build_factor_matrix(bundle: ThesisDataBundle) -> pd.DataFrame:
    """Build the common risk-factor matrix used by all three VaR engines."""
    factors: dict[str, pd.Series] = {}

    # Factor names stay explicit because the pricing layer maps shocks by name.
    for symbol, price_series in bundle.equities.items():
        factors[f"EQ::{symbol}"] = np.log(price_series / price_series.shift(1))

    factors["FX::USDSEK"] = np.log(bundle.usdsek / bundle.usdsek.shift(1))
    factors["RATE::UST10"] = bundle.ust10["Change_Bp"].astype(float)
    factors["RATE::USD1Y_IRS"] = bundle.usd1y_irs["Change_Bp"].astype(float)
    factors["VOL::AAPL_235P"] = np.log(
        bundle.aapl_option["Vol_Used"].astype(float) / bundle.aapl_option["Vol_Used"].astype(float).shift(1)
    )
    factors["VOL::VOLV_330C"] = np.log(
        bundle.volv_option["Vol_Used"].astype(float) / bundle.volv_option["Vol_Used"].astype(float).shift(1)
    )
    factors["SWAPTION::FWD_BP"] = (
        bundle.swaption["Forward_Swap_Rate_bp"].astype(float)
        - bundle.swaption["Forward_Swap_Rate_bp"].astype(float).shift(1)
    )
    factors["SWAPTION::VOL_LOG"] = np.log(
        bundle.swaption["ATM_Normal_Vol_bp"].astype(float)
        / bundle.swaption["ATM_Normal_Vol_bp"].astype(float).shift(1)
    )

    factor_frame = pd.DataFrame(factors, index=bundle.sample_dates)
    return factor_frame.dropna(how="any")
