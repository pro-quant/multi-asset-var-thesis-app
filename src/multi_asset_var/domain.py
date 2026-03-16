from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from multi_asset_var.data_io import ThesisDataBundle
from multi_asset_var.pricing import (
    bachelier_payer_swaption_greeks,
    bachelier_payer_swaption_price,
    bachelier_payer_swaption_price_vectorized,
    black_scholes_greeks,
    black_scholes_price,
    black_scholes_price_vectorized,
    fixed_coupon_bond_price,
    fixed_coupon_bond_price_vectorized,
)


def _fx_series_for_currency(bundle: ThesisDataBundle, currency: str) -> pd.Series:
    """Return the FX series used to express each position in SEK."""

    if currency.upper() == "USD":
        return bundle.usdsek.astype(float)
    return pd.Series(1.0, index=bundle.sample_dates)


def _log_move(shock: pd.Series, factor_name: str) -> float:
    """Read a log-return shock, defaulting to zero if the factor is absent."""

    return float(shock.get(factor_name, 0.0))


def _bp_move(shock: pd.Series, factor_name: str) -> float:
    """Read a basis-point shock, defaulting to zero if the factor is absent."""

    return float(shock.get(factor_name, 0.0))


@dataclass
class BasePosition:
    """Common interface for thesis instruments after they have been mapped into SEK P&L."""

    instrument_id: str
    display_name: str
    currency: str
    allocation_sek: float
    factor_names: tuple[str, ...]
    value_series: pd.Series

    def current_value(self, date: pd.Timestamp) -> float:
        return float(self.value_series.loc[date])

    def pnl_from_shock(self, date: pd.Timestamp, shock: pd.Series) -> float:
        raise NotImplementedError

    def pnl_from_shocks(self, date: pd.Timestamp, shocks: pd.DataFrame) -> np.ndarray:
        return np.array([self.pnl_from_shock(date, row) for _, row in shocks.iterrows()], dtype=float)

    def analytical_sensitivities(self, date: pd.Timestamp) -> dict[str, float]:
        return {}


class EquityPosition(BasePosition):
    """Equity exposure driven by stock returns and, for USD names, USD/SEK FX moves."""

    def __init__(
        self,
        instrument_id: str,
        price_series: pd.Series,
        allocation_sek: float,
        currency: str,
        bundle: ThesisDataBundle,
    ) -> None:
        fx_series = _fx_series_for_currency(bundle, currency)
        converted_prices = price_series.astype(float) * fx_series
        quantity = allocation_sek / float(converted_prices.iloc[0])
        value_series = quantity * converted_prices
        factor_names = (f"EQ::{instrument_id}",) if currency == "SEK" else (f"EQ::{instrument_id}", "FX::USDSEK")
        super().__init__(instrument_id, instrument_id, currency, allocation_sek, factor_names, value_series)
        self.price_series = price_series.astype(float)

    def pnl_from_shock(self, date: pd.Timestamp, shock: pd.Series) -> float:
        eq_return = _log_move(shock, f"EQ::{self.instrument_id}")
        fx_return = _log_move(shock, "FX::USDSEK") if self.currency == "USD" else 0.0
        current_value = self.current_value(date)
        return current_value * (np.exp(eq_return + fx_return) - 1.0)

    def pnl_from_shocks(self, date: pd.Timestamp, shocks: pd.DataFrame) -> np.ndarray:
        eq_returns = shocks[f"EQ::{self.instrument_id}"].to_numpy(dtype=float)
        if self.currency == "USD":
            fx_returns = shocks["FX::USDSEK"].to_numpy(dtype=float)
        else:
            fx_returns = 0.0
        current_value = self.current_value(date)
        return current_value * (np.exp(eq_returns + fx_returns) - 1.0)

    def analytical_sensitivities(self, date: pd.Timestamp) -> dict[str, float]:
        sensitivities = {f"EQ::{self.instrument_id}": self.current_value(date)}
        if self.currency == "USD":
            sensitivities["FX::USDSEK"] = self.current_value(date)
        return sensitivities


class BondPosition(BasePosition):
    """Reduced-form Treasury bond position driven by yield shocks and FX conversion."""

    def __init__(
        self,
        instrument_id: str,
        yield_frame: pd.DataFrame,
        allocation_sek: float,
        bundle: ThesisDataBundle,
        maturity_years: float,
    ) -> None:
        self.yield_series = yield_frame["Rate_Decimal"].astype(float)
        self.fx_series = bundle.usdsek.astype(float)
        self.coupon_rate = float(self.yield_series.iloc[0])
        self.maturity_years = maturity_years
        self.local_price_series = self.yield_series.apply(
            lambda y: fixed_coupon_bond_price(float(y), self.coupon_rate, maturity_years)
        )
        self.dv01_series = self.yield_series.apply(self._dv01_local)
        initial_fx = float(self.fx_series.iloc[0])
        initial_local_value = allocation_sek / initial_fx
        self.quantity = initial_local_value / float(self.local_price_series.iloc[0])

        # Roll the held bond value forward from daily DV01-based P&L.
        values = [allocation_sek]
        dates = list(bundle.sample_dates)
        for idx in range(1, len(dates)):
            prev_date = dates[idx - 1]
            date = dates[idx]
            delta_bp = float(yield_frame["Change_Bp"].fillna(0.0).astype(float).loc[date])
            fx = float(self.fx_series.loc[date])
            dv01_local = float(self.dv01_series.loc[prev_date]) * self.quantity
            pnl = -dv01_local * delta_bp * fx
            values.append(values[-1] + pnl)

        value_series = pd.Series(values, index=bundle.sample_dates, dtype=float)
        super().__init__(
            instrument_id,
            "10Y US Treasury Bond",
            "USD",
            allocation_sek,
            ("RATE::UST10", "FX::USDSEK"),
            value_series,
        )

    def _dv01_local(self, yield_decimal: float) -> float:
        """Approximate DV01 with a small symmetric yield bump."""

        up = fixed_coupon_bond_price(yield_decimal + 0.0001, self.coupon_rate, self.maturity_years)
        down = fixed_coupon_bond_price(yield_decimal - 0.0001, self.coupon_rate, self.maturity_years)
        return (down - up) / 2.0

    def pnl_from_shock(self, date: pd.Timestamp, shock: pd.Series) -> float:
        current_fx = float(self.fx_series.loc[date])
        new_fx = current_fx * np.exp(_log_move(shock, "FX::USDSEK"))
        dv01_local = float(self.dv01_series.loc[date]) * self.quantity
        delta_bp = _bp_move(shock, "RATE::UST10")
        return -dv01_local * delta_bp * new_fx

    def pnl_from_shocks(self, date: pd.Timestamp, shocks: pd.DataFrame) -> np.ndarray:
        current_fx = float(self.fx_series.loc[date])
        fx_moves = shocks["FX::USDSEK"].to_numpy(dtype=float)
        shocked_fx = current_fx * np.exp(fx_moves)
        dv01_local = float(self.dv01_series.loc[date]) * self.quantity
        delta_bp = shocks["RATE::UST10"].to_numpy(dtype=float)
        return -dv01_local * delta_bp * shocked_fx

    def analytical_sensitivities(self, date: pd.Timestamp) -> dict[str, float]:
        current_fx = float(self.fx_series.loc[date])
        current_value = self.current_value(date)
        dv01_local = float(self.dv01_series.loc[date]) * self.quantity
        return {
            "RATE::UST10": -dv01_local * current_fx,
            "FX::USDSEK": current_value,
        }


class SwapPosition(BasePosition):
    """Reduced-form IRS position mapped through PV01 and daily par-rate changes."""

    def __init__(
        self,
        instrument_id: str,
        rate_frame: pd.DataFrame,
        allocation_sek: float,
        bundle: ThesisDataBundle,
        maturity_years: float,
        pay_fixed: bool,
    ) -> None:
        self.change_bp_series = rate_frame["Change_Bp"].fillna(0.0).astype(float)
        self.fx_series = bundle.usdsek.astype(float)
        self.direction = 1.0 if pay_fixed else -1.0
        notional_usd = allocation_sek / float(self.fx_series.iloc[0])
        self.pv01_usd = notional_usd * maturity_years * 0.0001

        values = [allocation_sek]
        for idx, date in enumerate(bundle.sample_dates[1:], start=1):
            delta_bp = float(self.change_bp_series.loc[date])
            fx = float(self.fx_series.loc[date])
            pnl = self.direction * self.pv01_usd * delta_bp * fx
            values.append(values[idx - 1] + pnl)

        value_series = pd.Series(values, index=bundle.sample_dates, dtype=float)
        super().__init__(
            instrument_id,
            "USD 1Y IRS",
            "USD",
            allocation_sek,
            ("RATE::USD1Y_IRS", "FX::USDSEK"),
            value_series,
        )

    def pnl_from_shock(self, date: pd.Timestamp, shock: pd.Series) -> float:
        current_fx = float(self.fx_series.loc[date])
        new_fx = current_fx * np.exp(_log_move(shock, "FX::USDSEK"))
        delta_bp = _bp_move(shock, "RATE::USD1Y_IRS")
        return self.direction * self.pv01_usd * delta_bp * new_fx

    def pnl_from_shocks(self, date: pd.Timestamp, shocks: pd.DataFrame) -> np.ndarray:
        current_fx = float(self.fx_series.loc[date])
        new_fx = current_fx * np.exp(shocks["FX::USDSEK"].to_numpy(dtype=float))
        delta_bp = shocks["RATE::USD1Y_IRS"].to_numpy(dtype=float)
        return self.direction * self.pv01_usd * delta_bp * new_fx

    def analytical_sensitivities(self, date: pd.Timestamp) -> dict[str, float]:
        current_fx = float(self.fx_series.loc[date])
        current_value = self.current_value(date)
        return {
            "RATE::USD1Y_IRS": self.direction * self.pv01_usd * current_fx,
            "FX::USDSEK": current_value,
        }


class OptionPosition(BasePosition):
    """Equity option exposure repriced from underlying, volatility, rate, and FX shocks."""

    def __init__(
        self,
        instrument_id: str,
        dataset: pd.DataFrame,
        allocation_sek: float,
        currency: str,
        underlying_factor: str,
        vol_factor: str,
        rate_factor: str | None,
        bundle: ThesisDataBundle,
    ) -> None:
        self.dataset = dataset.copy()
        self.underlying_factor = underlying_factor
        self.vol_factor = vol_factor
        self.rate_factor = rate_factor
        self.fx_series = _fx_series_for_currency(bundle, currency).astype(float)
        local_prices = self.dataset.apply(
            lambda row: black_scholes_price(
                float(row["Underlying_Price"]),
                float(row["Strike"]),
                max(float(row["T"]), 1.0 / 260.0),
                float(row["Risk_Free_Rate"]),
                float(row["Vol_Used"]),
                str(row["Option_Type"]),
            ),
            axis=1,
        )
        converted_prices = local_prices * self.fx_series
        self.quantity = allocation_sek / float(converted_prices.iloc[0])
        value_series = self.quantity * converted_prices

        factor_names = [underlying_factor, vol_factor]
        if rate_factor is not None:
            factor_names.append(rate_factor)
        if currency == "USD":
            factor_names.append("FX::USDSEK")

        super().__init__(instrument_id, instrument_id, currency, allocation_sek, tuple(factor_names), value_series)

    def pnl_from_shock(self, date: pd.Timestamp, shock: pd.Series) -> float:
        row = self.dataset.loc[date]
        current_fx = float(self.fx_series.loc[date])
        shocked_fx = current_fx * np.exp(_log_move(shock, "FX::USDSEK")) if self.currency == "USD" else 1.0

        base_spot = float(row["Underlying_Price"])
        strike = float(row["Strike"])
        base_maturity = max(float(row["T"]), 1.0 / 260.0)
        shocked_maturity = max(base_maturity - 1.0 / 260.0, 1.0 / 260.0)
        base_rate = float(row["Risk_Free_Rate"])
        base_vol = float(row["Vol_Used"])
        option_type = str(row["Option_Type"])

        # The shocked scenario is treated as a one-day move forward in time.
        shocked_spot = base_spot * np.exp(_log_move(shock, self.underlying_factor))
        shocked_vol = base_vol * np.exp(_log_move(shock, self.vol_factor))
        shocked_rate = base_rate + (_bp_move(shock, self.rate_factor) / 10000.0 if self.rate_factor else 0.0)

        current_local = black_scholes_price(base_spot, strike, base_maturity, base_rate, base_vol, option_type)
        shocked_local = black_scholes_price(
            shocked_spot,
            strike,
            shocked_maturity,
            shocked_rate,
            max(shocked_vol, 1e-8),
            option_type,
        )
        current_value = self.quantity * current_local * current_fx
        shocked_value = self.quantity * shocked_local * shocked_fx
        return shocked_value - current_value

    def pnl_from_shocks(self, date: pd.Timestamp, shocks: pd.DataFrame) -> np.ndarray:
        row = self.dataset.loc[date]
        current_fx = float(self.fx_series.loc[date])
        shocked_fx = (
            current_fx * np.exp(shocks["FX::USDSEK"].to_numpy(dtype=float))
            if self.currency == "USD"
            else np.ones(len(shocks), dtype=float)
        )

        base_spot = float(row["Underlying_Price"])
        strike = float(row["Strike"])
        base_maturity = max(float(row["T"]), 1.0 / 260.0)
        shocked_maturity = max(base_maturity - 1.0 / 260.0, 1.0 / 260.0)
        base_rate = float(row["Risk_Free_Rate"])
        base_vol = float(row["Vol_Used"])
        option_type = str(row["Option_Type"])

        shocked_spot = base_spot * np.exp(shocks[self.underlying_factor].to_numpy(dtype=float))
        shocked_vol = base_vol * np.exp(shocks[self.vol_factor].to_numpy(dtype=float))
        if self.rate_factor is not None:
            shocked_rate = base_rate + shocks[self.rate_factor].to_numpy(dtype=float) / 10000.0
        else:
            shocked_rate = np.full(len(shocks), base_rate, dtype=float)

        current_local = black_scholes_price(base_spot, strike, base_maturity, base_rate, base_vol, option_type)
        shocked_local = black_scholes_price_vectorized(
            shocked_spot,
            strike,
            shocked_maturity,
            shocked_rate,
            np.maximum(shocked_vol, 1e-8),
            option_type,
        )
        current_value = self.quantity * current_local * current_fx
        shocked_values = self.quantity * shocked_local * shocked_fx
        return shocked_values - current_value

    def analytical_sensitivities(self, date: pd.Timestamp) -> dict[str, float]:
        row = self.dataset.loc[date]
        spot = float(row["Underlying_Price"])
        strike = float(row["Strike"])
        maturity = max(float(row["T"]), 1.0 / 260.0)
        rate = float(row["Risk_Free_Rate"])
        vol = float(row["Vol_Used"])
        option_type = str(row["Option_Type"])
        fx = float(self.fx_series.loc[date])
        delta, vega, rho = black_scholes_greeks(spot, strike, maturity, rate, vol, option_type)

        sensitivities = {
            self.underlying_factor: self.quantity * fx * delta * spot,
            self.vol_factor: self.quantity * fx * vega * vol,
        }
        if self.rate_factor is not None:
            sensitivities[self.rate_factor] = self.quantity * fx * rho / 10000.0
        if self.currency == "USD":
            sensitivities["FX::USDSEK"] = self.current_value(date)
        return sensitivities


class SwaptionPosition(BasePosition):
    """SEK payer swaption priced with the Bachelier model used in the thesis."""

    def __init__(self, instrument_id: str, dataset: pd.DataFrame, allocation_sek: float) -> None:
        self.dataset = dataset.copy()
        local_prices = self.dataset.apply(
            lambda row: bachelier_payer_swaption_price(
                float(row["Forward_Swap_Rate_bp"]),
                float(row["Strike_bp"]),
                float(row["ATM_Normal_Vol_bp"]),
                float(row["Option_Expiry_Years"]),
                float(row["Annuity"]),
                float(row["Notional_SEK"]),
            ),
            axis=1,
        )
        self.quantity = allocation_sek / float(local_prices.iloc[0])
        value_series = self.quantity * local_prices
        super().__init__(
            instrument_id,
            instrument_id,
            "SEK",
            allocation_sek,
            ("SWAPTION::FWD_BP", "SWAPTION::VOL_LOG"),
            value_series,
        )

    def pnl_from_shock(self, date: pd.Timestamp, shock: pd.Series) -> float:
        row = self.dataset.loc[date]
        current_forward = float(row["Forward_Swap_Rate_bp"])
        current_vol = float(row["ATM_Normal_Vol_bp"])
        strike_bp = float(row["Strike_bp"])
        annuity = float(row["Annuity"])
        notional_sek = float(row["Notional_SEK"])
        maturity_years = float(row["Option_Expiry_Years"])

        shocked_forward = current_forward + _bp_move(shock, "SWAPTION::FWD_BP")
        shocked_vol = current_vol * np.exp(_log_move(shock, "SWAPTION::VOL_LOG"))

        current_local = bachelier_payer_swaption_price(
            current_forward, strike_bp, current_vol, maturity_years, annuity, notional_sek
        )
        shocked_local = bachelier_payer_swaption_price(
            shocked_forward, strike_bp, shocked_vol, maturity_years, annuity, notional_sek
        )
        return self.quantity * (shocked_local - current_local)

    def pnl_from_shocks(self, date: pd.Timestamp, shocks: pd.DataFrame) -> np.ndarray:
        row = self.dataset.loc[date]
        current_forward = float(row["Forward_Swap_Rate_bp"])
        current_vol = float(row["ATM_Normal_Vol_bp"])
        strike_bp = float(row["Strike_bp"])
        annuity = float(row["Annuity"])
        notional_sek = float(row["Notional_SEK"])
        maturity_years = float(row["Option_Expiry_Years"])

        shocked_forward = current_forward + shocks["SWAPTION::FWD_BP"].to_numpy(dtype=float)
        shocked_vol = current_vol * np.exp(shocks["SWAPTION::VOL_LOG"].to_numpy(dtype=float))

        current_local = bachelier_payer_swaption_price(
            current_forward, strike_bp, current_vol, maturity_years, annuity, notional_sek
        )
        shocked_local = bachelier_payer_swaption_price_vectorized(
            shocked_forward,
            strike_bp,
            shocked_vol,
            maturity_years,
            annuity,
            notional_sek,
        )
        return self.quantity * (shocked_local - current_local)

    def analytical_sensitivities(self, date: pd.Timestamp) -> dict[str, float]:
        row = self.dataset.loc[date]
        delta_per_decimal, vega_per_decimal = bachelier_payer_swaption_greeks(
            float(row["Forward_Swap_Rate_bp"]),
            float(row["Strike_bp"]),
            float(row["ATM_Normal_Vol_bp"]),
            float(row["Option_Expiry_Years"]),
            float(row["Annuity"]),
            float(row["Notional_SEK"]),
        )
        vol_decimal = float(row["ATM_Normal_Vol_bp"]) / 10000.0
        return {
            "SWAPTION::FWD_BP": self.quantity * delta_per_decimal / 10000.0,
            "SWAPTION::VOL_LOG": self.quantity * vega_per_decimal * vol_decimal,
        }


class ThesisPortfolio:
    """Aggregate the thesis instruments and normalize them back to the target portfolio size."""

    def __init__(self, positions: list[BasePosition]) -> None:
        self.positions = positions
        total = positions[0].value_series.copy() * 0.0
        for position in positions:
            total = total.add(position.value_series, fill_value=0.0)
        self.value_series = total

    def current_value(self, date: pd.Timestamp) -> float:
        return float(self.value_series.loc[date])

    def scale_factor(self, date: pd.Timestamp, target_value: float) -> float:
        """Rescale the live mark-to-market portfolio back to the thesis target value."""

        current = self.current_value(date)
        if current == 0.0:
            raise ValueError("Portfolio value is zero; cannot normalize portfolio.")
        return float(target_value / current)

    def allocations_table(self) -> pd.DataFrame:
        rows = []
        initial_total = float(self.value_series.iloc[0])
        for position in self.positions:
            rows.append(
                {
                    "Instrument": position.display_name,
                    "Type": position.__class__.__name__.replace("Position", ""),
                    "Initial Value (SEK)": round(float(position.value_series.iloc[0]), 2),
                    "Weight": round(float(position.value_series.iloc[0]) / initial_total, 6),
                }
            )
        return pd.DataFrame(rows)

    def scenario_pnl(self, date: pd.Timestamp, shock: pd.Series) -> float:
        return float(sum(position.pnl_from_shock(date, shock) for position in self.positions))

    def normalized_scenario_pnl(self, date: pd.Timestamp, shock: pd.Series, target_value: float) -> float:
        return self.scale_factor(date, target_value) * self.scenario_pnl(date, shock)

    def normalized_scenario_pnls(self, date: pd.Timestamp, shocks: pd.DataFrame, target_value: float) -> np.ndarray:
        scale = self.scale_factor(date, target_value)
        total = np.zeros(len(shocks), dtype=float)
        for position in self.positions:
            total += position.pnl_from_shocks(date, shocks)
        return scale * total

    def normalized_realized_pnl(self, current_date: pd.Timestamp, next_date: pd.Timestamp, target_value: float) -> float:
        """Convert realized held-position P&L into the normalized thesis portfolio scale."""

        raw_pnl = float(self.value_series.loc[next_date] - self.value_series.loc[current_date])
        return self.scale_factor(current_date, target_value) * raw_pnl

    def numerical_sensitivities(self, date: pd.Timestamp, factor_names: list[str], target_value: float | None = None) -> pd.Series:
        sensitivities: dict[str, float] = {}
        for factor in factor_names:
            bump = 1.0 if "RATE::" in factor or factor == "SWAPTION::FWD_BP" else 1e-4
            if target_value is None:
                pnl_up = self.scenario_pnl(date, pd.Series({factor: bump}))
                pnl_down = self.scenario_pnl(date, pd.Series({factor: -bump}))
            else:
                pnl_up = self.normalized_scenario_pnl(date, pd.Series({factor: bump}), target_value)
                pnl_down = self.normalized_scenario_pnl(date, pd.Series({factor: -bump}), target_value)
            sensitivities[factor] = (pnl_up - pnl_down) / (2.0 * bump)
        return pd.Series(sensitivities)

    def analytical_sensitivities(self, date: pd.Timestamp, factor_names: list[str], target_value: float | None = None) -> pd.Series:
        totals = {factor: 0.0 for factor in factor_names}
        for position in self.positions:
            for factor, sensitivity in position.analytical_sensitivities(date).items():
                if factor in totals:
                    totals[factor] += sensitivity
        result = pd.Series(totals, dtype=float)
        if target_value is not None:
            result *= self.scale_factor(date, target_value)
        return result


def build_thesis_portfolio(bundle: ThesisDataBundle, portfolio_config: dict, final_weights: dict[str, float]) -> ThesisPortfolio:
    """Instantiate the thesis portfolio directly from the configuration and data bundle."""

    total_value = float(portfolio_config["total_portfolio_value_sek"])
    positions: list[BasePosition] = []

    for symbol in portfolio_config["index_raw_scores"]:
        positions.append(
            EquityPosition(
                instrument_id=symbol,
                price_series=bundle.equities[symbol],
                allocation_sek=total_value * final_weights[symbol],
                currency="SEK",
                bundle=bundle,
            )
        )

    for symbol in ("AAPL", "MSFT"):
        positions.append(
            EquityPosition(
                instrument_id=symbol,
                price_series=bundle.equities[symbol],
                allocation_sek=total_value * final_weights[symbol],
                currency="USD",
                bundle=bundle,
            )
        )

    bond_config = portfolio_config["positions"]["UST10_BOND"]
    positions.append(
        BondPosition(
            instrument_id="UST10_BOND",
            yield_frame=bundle.ust10,
            allocation_sek=total_value * final_weights["UST10_BOND"],
            bundle=bundle,
            maturity_years=float(bond_config["maturity_years"]),
        )
    )

    swap_config = portfolio_config["positions"]["USD1Y_IRS"]
    positions.append(
        SwapPosition(
            instrument_id="USD1Y_IRS",
            rate_frame=bundle.usd1y_irs,
            allocation_sek=total_value * final_weights["USD1Y_IRS"],
            bundle=bundle,
            maturity_years=float(swap_config["maturity_years"]),
            pay_fixed=bool(swap_config["pay_fixed"]),
        )
    )

    aapl_option_config = portfolio_config["positions"]["AAPL_235P"]
    positions.append(
        OptionPosition(
            instrument_id="AAPL_235P",
            dataset=bundle.aapl_option,
            allocation_sek=total_value * final_weights["AAPL_235P"],
            currency="USD",
            underlying_factor=aapl_option_config["underlying_factor"],
            vol_factor=aapl_option_config["vol_factor"],
            rate_factor=aapl_option_config["rate_factor"],
            bundle=bundle,
        )
    )

    volv_option_config = portfolio_config["positions"]["VOLV_330C"]
    positions.append(
        OptionPosition(
            instrument_id="VOLV_330C",
            dataset=bundle.volv_option,
            allocation_sek=total_value * final_weights["VOLV_330C"],
            currency="SEK",
            underlying_factor=volv_option_config["underlying_factor"],
            vol_factor=volv_option_config["vol_factor"],
            rate_factor=None,
            bundle=bundle,
        )
    )

    positions.append(
        SwaptionPosition(
            instrument_id="SEK_1Yx5Y_PAYER",
            dataset=bundle.swaption,
            allocation_sek=total_value * final_weights["SEK_1Yx5Y_PAYER"],
        )
    )

    return ThesisPortfolio(positions)
