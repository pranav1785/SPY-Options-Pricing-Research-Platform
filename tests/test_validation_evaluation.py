import numpy as np
import pandas as pd

from spy_options.config import load_config
from spy_options.evaluation import arbitrage_diagnostics, regression_metrics
from spy_options.validation import expanding_walk_forward


def test_walk_forward_is_chronological_and_final_is_untouched():
    dates = pd.bdate_range("2024-01-01", periods=80, tz="UTC")
    frame = pd.DataFrame({"quote_date": dates})
    folds, final_dates = expanding_walk_forward(frame, load_config())
    assert folds
    for fold in folds:
        assert max(fold.train_dates) < min(fold.validation_dates)
        assert not set(fold.validation_dates).intersection(final_dates)


def test_metrics_are_zero_for_exact_prediction():
    frame = pd.DataFrame(
        {
            "predicted_iv": [0.2, 0.3],
            "market_iv": [0.2, 0.3],
            "predicted_price": [5.0, 6.0],
            "mid_price": [5.0, 6.0],
            "predicted_vega": [10.0, 12.0],
        }
    )
    assert all(value == 0 for value in regression_metrics(frame).values())


def test_arbitrage_bounds_detect_violation():
    frame = pd.DataFrame(
        {
            "quote_date": pd.to_datetime(["2024-01-02"], utc=True),
            "expiry": pd.to_datetime(["2024-02-02"], utc=True),
            "option_type": ["c"],
            "strike": [100.0],
            "spot": [100.0],
            "time_to_expiry": [31 / 365.25],
            "risk_free_rate": [0.04],
            "dividend_yield": [0.01],
            "predicted_price": [150.0],
        }
    )
    assert arbitrage_diagnostics(frame)["intrinsic_or_upper_bound"] == 1

