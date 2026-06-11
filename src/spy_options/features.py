from __future__ import annotations

import numpy as np
import pandas as pd

from .pricing import OptionContract, black_scholes, implied_volatility


LEAKAGE_COLUMNS = {
    "bid",
    "ask",
    "mid_price",
    "vendor_iv",
    "market_iv",
    "observed_price",
    "predicted_iv",
    "predicted_price",
}

BASE_FEATURES = [
    "log_moneyness",
    "time_to_expiry",
    "risk_free_rate",
    "dividend_yield",
    "relative_spread",
    "log_volume",
    "log_open_interest",
    "low_liquidity",
    "is_put",
    "skew_proxy",
    "term_structure_proxy",
    "regime_code",
]


def _market_iv(row: pd.Series) -> float:
    contract = OptionContract(
        row.spot,
        row.strike,
        row.time_to_expiry,
        row.risk_free_rate,
        row.dividend_yield,
        row.option_type,
    )
    try:
        return implied_volatility(row.mid_price, contract)
    except ValueError:
        return np.nan


def _spot_history(data: pd.DataFrame, config: dict) -> pd.DataFrame:
    spot = (
        data[["quote_date", "spot"]]
        .drop_duplicates("quote_date")
        .sort_values("quote_date")
        .set_index("quote_date")
    )
    daily_return = np.log(spot["spot"]).diff()
    for window in config["features"]["return_windows"]:
        spot[f"return_{window}d"] = np.log(spot["spot"] / spot["spot"].shift(window))
    for window in config["features"]["realized_vol_windows"]:
        spot[f"realized_vol_{window}d"] = (
            daily_return.rolling(window, min_periods=max(2, window // 2)).std() * np.sqrt(252)
        )
    return spot.reset_index()


def prepare_features(data: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, list[str]]:
    frame = data.copy()
    frame["market_iv"] = frame.apply(_market_iv, axis=1)
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna(subset=["market_iv"])
    frame = frame[frame["market_iv"].between(config["iv_floor"], config["iv_cap"])].copy()
    frame = frame.merge(_spot_history(frame, config), on=["quote_date", "spot"], how="left")
    frame["log_moneyness"] = np.log(frame["strike"] / frame["spot"])
    frame["log_volume"] = np.log1p(frame["volume"].clip(lower=0))
    frame["log_open_interest"] = np.log1p(frame["open_interest"].clip(lower=0))
    frame["is_put"] = (frame["option_type"] == "p").astype(int)
    frame["moneyness_bucket"] = pd.cut(
        frame["log_moneyness"],
        [-np.inf, -0.12, -0.04, 0.04, 0.12, np.inf],
        labels=["deep_itm_call", "itm_call", "atm", "otm_call", "deep_otm_call"],
    ).astype(str)
    frame["maturity_bucket"] = pd.cut(
        frame["days_to_expiry"],
        [0, 21, 60, 180, np.inf],
        labels=["short", "medium", "long", "very_long"],
    ).astype(str)

    # Lagged cross-sectional summaries are safe because they use prior quote dates only.
    daily = frame.groupby("quote_date", observed=True).agg(
        daily_atm_iv=("market_iv", lambda x: float(x.median())),
        daily_skew=("market_iv", lambda x: float(x.quantile(0.25) - x.quantile(0.75))),
    )
    frame = frame.merge(
        daily.shift(1).rename(
            columns={"daily_atm_iv": "term_structure_proxy", "daily_skew": "skew_proxy"}
        ),
        left_on="quote_date",
        right_index=True,
        how="left",
    )
    rv_col = f"realized_vol_{max(config['features']['realized_vol_windows'])}d"
    rv = frame[["quote_date", rv_col]].drop_duplicates().sort_values("quote_date")
    expanding_low = rv[rv_col].expanding(min_periods=5).quantile(0.33).shift(1)
    expanding_high = rv[rv_col].expanding(min_periods=5).quantile(0.67).shift(1)
    rv["regime_code"] = np.select(
        [rv[rv_col] <= expanding_low, rv[rv_col] >= expanding_high], [0, 2], default=1
    )
    frame = frame.merge(rv[["quote_date", "regime_code"]], on="quote_date", how="left")
    frame["regime"] = frame["regime_code"].map({0: "low", 1: "medium", 2: "high"})

    dynamic = [
        f"return_{w}d" for w in config["features"]["return_windows"]
    ] + [f"realized_vol_{w}d" for w in config["features"]["realized_vol_windows"]]
    feature_columns = BASE_FEATURES + dynamic
    if LEAKAGE_COLUMNS.intersection(feature_columns):
        raise AssertionError("Leakage column entered the feature set")
    frame[feature_columns] = frame[feature_columns].replace([np.inf, -np.inf], np.nan)
    return frame.sort_values(["quote_date", "expiry", "strike", "option_type"]), feature_columns


def add_baseline_prices(frame: pd.DataFrame, volatility_column: str) -> pd.DataFrame:
    result = frame.copy()
    outputs = result.apply(
        lambda row: black_scholes(
            OptionContract(
                row.spot,
                row.strike,
                row.time_to_expiry,
                row.risk_free_rate,
                row.dividend_yield,
                row.option_type,
            ),
            float(row[volatility_column]),
        ),
        axis=1,
    )
    for field in ("price", "delta", "gamma", "vega", "theta", "rho"):
        result[f"predicted_{field}"] = [getattr(output, field) for output in outputs]
    return result

