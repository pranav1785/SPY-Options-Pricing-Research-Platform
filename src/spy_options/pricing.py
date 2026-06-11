from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt


@dataclass(frozen=True)
class OptionContract:
    spot: float
    strike: float
    time_to_expiry: float
    risk_free_rate: float
    dividend_yield: float
    option_type: str


@dataclass(frozen=True)
class PricingResult:
    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


def intrinsic_value(contract: OptionContract) -> float:
    sign = 1.0 if contract.option_type.lower().startswith("c") else -1.0
    return max(sign * (contract.spot - contract.strike), 0.0)


def black_scholes(contract: OptionContract, volatility: float) -> PricingResult:
    s, k, t, r, q = (
        contract.spot,
        contract.strike,
        contract.time_to_expiry,
        contract.risk_free_rate,
        contract.dividend_yield,
    )
    is_call = contract.option_type.lower().startswith("c")
    if s <= 0 or k <= 0:
        raise ValueError("spot and strike must be positive")
    if t <= 0:
        price = intrinsic_value(contract)
        delta = (1.0 if s > k else 0.0) if is_call else (-1.0 if s < k else 0.0)
        return PricingResult(price, delta, 0.0, 0.0, 0.0, 0.0)
    if volatility <= 1e-12:
        forward_pv = s * exp(-q * t) - k * exp(-r * t)
        price = max(forward_pv, 0.0) if is_call else max(-forward_pv, 0.0)
        return PricingResult(price, float("nan"), 0.0, 0.0, 0.0, 0.0)

    root_t = sqrt(t)
    d1 = (log(s / k) + (r - q + 0.5 * volatility**2) * t) / (volatility * root_t)
    d2 = d1 - volatility * root_t
    disc_q, disc_r = exp(-q * t), exp(-r * t)
    gamma = disc_q * _pdf(d1) / (s * volatility * root_t)
    vega = s * disc_q * _pdf(d1) * root_t
    common_theta = -(s * disc_q * _pdf(d1) * volatility) / (2.0 * root_t)
    if is_call:
        price = s * disc_q * _cdf(d1) - k * disc_r * _cdf(d2)
        delta = disc_q * _cdf(d1)
        theta = common_theta - r * k * disc_r * _cdf(d2) + q * s * disc_q * _cdf(d1)
        rho = k * t * disc_r * _cdf(d2)
    else:
        price = k * disc_r * _cdf(-d2) - s * disc_q * _cdf(-d1)
        delta = disc_q * (_cdf(d1) - 1.0)
        theta = common_theta + r * k * disc_r * _cdf(-d2) - q * s * disc_q * _cdf(-d1)
        rho = -k * t * disc_r * _cdf(-d2)
    return PricingResult(price, delta, gamma, vega, theta / 365.25, rho / 100.0)


def implied_volatility(
    market_price: float,
    contract: OptionContract,
    lower: float = 1e-4,
    upper: float = 5.0,
    tolerance: float = 1e-7,
    max_iterations: int = 150,
) -> float:
    if market_price < intrinsic_value(contract) - tolerance:
        raise ValueError("market price is below intrinsic value")
    lower_price = black_scholes(contract, lower).price
    upper_price = black_scholes(contract, upper).price
    if not lower_price - tolerance <= market_price <= upper_price + tolerance:
        raise ValueError("market price is outside the solvable volatility range")
    lo, hi = lower, upper
    for _ in range(max_iterations):
        mid = (lo + hi) / 2.0
        price = black_scholes(contract, mid).price
        if abs(price - market_price) <= tolerance:
            return mid
        if price < market_price:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

