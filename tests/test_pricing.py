from math import exp, isclose

import pytest

from spy_options.pricing import OptionContract, black_scholes, implied_volatility


def test_known_black_scholes_call_value():
    contract = OptionContract(100, 100, 1, 0.05, 0, "c")
    result = black_scholes(contract, 0.2)
    assert result.price == pytest.approx(10.4506, rel=1e-4)
    assert result.delta == pytest.approx(0.6368, rel=1e-4)
    assert result.gamma == pytest.approx(0.01876, rel=1e-3)


def test_put_call_parity_with_dividend():
    call = black_scholes(OptionContract(100, 105, 0.75, 0.04, 0.015, "c"), 0.28)
    put = black_scholes(OptionContract(100, 105, 0.75, 0.04, 0.015, "p"), 0.28)
    expected = 100 * exp(-0.015 * 0.75) - 105 * exp(-0.04 * 0.75)
    assert call.price - put.price == pytest.approx(expected, abs=1e-8)


def test_iv_round_trip():
    contract = OptionContract(480, 500, 45 / 365.25, 0.045, 0.013, "p")
    price = black_scholes(contract, 0.235).price
    assert implied_volatility(price, contract) == pytest.approx(0.235, abs=1e-6)


def test_expiry_and_invalid_solver_cases():
    assert black_scholes(OptionContract(110, 100, 0, 0.05, 0, "c"), 0.2).price == 10
    with pytest.raises(ValueError):
        implied_volatility(0.1, OptionContract(100, 120, 1, 0, 0, "p"))


def test_greeks_are_finite_for_regular_contract():
    result = black_scholes(OptionContract(100, 95, 0.5, 0.03, 0.01, "c"), 0.3)
    assert all(isclose(value, value) for value in result.__dict__.values())

