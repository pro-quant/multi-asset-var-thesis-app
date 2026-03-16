from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm


def black_scholes_price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: str,
) -> float:
    """Price one European equity option with Black-Scholes."""
    if maturity <= 0.0:
        return max(spot - strike, 0.0) if option_type.lower() == "call" else max(strike - spot, 0.0)

    sigma_sqrt_t = max(volatility, 1e-10) * math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate + 0.5 * volatility * volatility) * maturity) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t

    if option_type.lower() == "call":
        return spot * norm.cdf(d1) - strike * math.exp(-rate * maturity) * norm.cdf(d2)
    return strike * math.exp(-rate * maturity) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def black_scholes_greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    volatility: float,
    option_type: str,
) -> tuple[float, float, float]:
    """Return delta, vega, and rho for the Black-Scholes option."""
    maturity = max(maturity, 1e-10)
    volatility = max(volatility, 1e-10)
    sigma_sqrt_t = volatility * math.sqrt(maturity)
    d1 = (math.log(spot / strike) + (rate + 0.5 * volatility * volatility) * maturity) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t

    if option_type.lower() == "call":
        delta = norm.cdf(d1)
        rho = strike * maturity * math.exp(-rate * maturity) * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        rho = -strike * maturity * math.exp(-rate * maturity) * norm.cdf(-d2)

    vega = spot * norm.pdf(d1) * math.sqrt(maturity)
    return delta, vega, rho


def black_scholes_price_vectorized(
    spot: np.ndarray,
    strike: float,
    maturity: float,
    rate: np.ndarray,
    volatility: np.ndarray,
    option_type: str,
) -> np.ndarray:
    """Vectorized Black-Scholes pricing for Monte Carlo scenarios."""
    maturity = max(maturity, 1e-10)
    spot = np.asarray(spot, dtype=float)
    rate = np.asarray(rate, dtype=float)
    volatility = np.maximum(np.asarray(volatility, dtype=float), 1e-10)

    sigma_sqrt_t = volatility * np.sqrt(maturity)
    d1 = (np.log(spot / strike) + (rate + 0.5 * volatility * volatility) * maturity) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t

    if option_type.lower() == "call":
        return spot * norm.cdf(d1) - strike * np.exp(-rate * maturity) * norm.cdf(d2)
    return strike * np.exp(-rate * maturity) * norm.cdf(-d2) - spot * norm.cdf(-d1)


def bachelier_payer_swaption_price(
    forward_bp: float,
    strike_bp: float,
    normal_vol_bp: float,
    maturity_years: float,
    annuity: float,
    notional_sek: float,
) -> float:
    """Price the thesis payer swaption from forward rate and normal volatility."""
    forward = forward_bp / 10000.0
    strike = strike_bp / 10000.0
    sigma = max(normal_vol_bp / 10000.0, 1e-10)
    tenor = max(maturity_years, 1e-10)

    d = (forward - strike) / (sigma * math.sqrt(tenor))
    intrinsic = (forward - strike) * norm.cdf(d)
    time_value = sigma * math.sqrt(tenor) * norm.pdf(d)
    return notional_sek * annuity * (intrinsic + time_value)


def bachelier_payer_swaption_greeks(
    forward_bp: float,
    strike_bp: float,
    normal_vol_bp: float,
    maturity_years: float,
    annuity: float,
    notional_sek: float,
) -> tuple[float, float]:
    """Return forward-rate delta and normal-vol vega for the swaption."""
    forward = forward_bp / 10000.0
    strike = strike_bp / 10000.0
    sigma = max(normal_vol_bp / 10000.0, 1e-10)
    tenor = max(maturity_years, 1e-10)
    d = (forward - strike) / (sigma * math.sqrt(tenor))
    delta_per_decimal = notional_sek * annuity * norm.cdf(d)
    vega_per_decimal = notional_sek * annuity * math.sqrt(tenor) * norm.pdf(d)
    return delta_per_decimal, vega_per_decimal


def bachelier_payer_swaption_price_vectorized(
    forward_bp: np.ndarray,
    strike_bp: float,
    normal_vol_bp: np.ndarray,
    maturity_years: float,
    annuity: float,
    notional_sek: float,
) -> np.ndarray:
    """Vectorized Bachelier pricing for simulated swaption scenarios."""
    tenor = max(maturity_years, 1e-10)
    forward = np.asarray(forward_bp, dtype=float) / 10000.0
    strike = strike_bp / 10000.0
    sigma = np.maximum(np.asarray(normal_vol_bp, dtype=float) / 10000.0, 1e-10)
    d = (forward - strike) / (sigma * np.sqrt(tenor))
    intrinsic = (forward - strike) * norm.cdf(d)
    time_value = sigma * np.sqrt(tenor) * norm.pdf(d)
    return notional_sek * annuity * (intrinsic + time_value)


def fixed_coupon_bond_price(
    yield_decimal: float,
    coupon_rate: float,
    maturity_years: float = 10.0,
    face_value: float = 100.0,
    payments_per_year: int = 2,
) -> float:
    """Price a plain fixed-coupon bond from yield to maturity."""
    periods = int(maturity_years * payments_per_year)
    period_yield = yield_decimal / payments_per_year
    coupon_cashflow = face_value * coupon_rate / payments_per_year

    price = 0.0
    for step in range(1, periods + 1):
        price += coupon_cashflow / ((1.0 + period_yield) ** step)
    price += face_value / ((1.0 + period_yield) ** periods)
    return price


def fixed_coupon_bond_price_vectorized(
    yield_decimal: np.ndarray,
    coupon_rate: float,
    maturity_years: float = 10.0,
    face_value: float = 100.0,
    payments_per_year: int = 2,
) -> np.ndarray:
    """Vectorized bond pricer used when many yield scenarios are needed."""
    yields = np.asarray(yield_decimal, dtype=float)
    periods = int(maturity_years * payments_per_year)
    period_yield = yields / payments_per_year
    coupon_cashflow = face_value * coupon_rate / payments_per_year

    price = np.zeros_like(yields, dtype=float)
    for step in range(1, periods + 1):
        price += coupon_cashflow / ((1.0 + period_yield) ** step)
    price += face_value / ((1.0 + period_yield) ** periods)
    return price
