"""SPY options pricing research platform."""

from .pricing import OptionContract, PricingResult, black_scholes, implied_volatility

__all__ = ["OptionContract", "PricingResult", "black_scholes", "implied_volatility"]
__version__ = "0.1.0"

