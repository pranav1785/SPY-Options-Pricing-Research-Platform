from __future__ import annotations

import numpy as np
import pandas as pd


def regression_metrics(frame: pd.DataFrame) -> dict[str, float]:
    iv_error = frame["predicted_iv"] - frame["market_iv"]
    price_error = frame["predicted_price"] - frame["mid_price"]
    scale = frame["mid_price"].clip(lower=0.05)
    weights = frame.get("predicted_vega", pd.Series(1.0, index=frame.index)).abs()
    weights = weights / weights.sum() if weights.sum() else np.ones(len(frame)) / len(frame)
    return {
        "iv_rmse": float(np.sqrt(np.mean(iv_error**2))),
        "iv_mae": float(np.mean(np.abs(iv_error))),
        "price_rmse": float(np.sqrt(np.mean(price_error**2))),
        "price_mae": float(np.mean(np.abs(price_error))),
        "mean_relative_price_error": float(np.mean(np.abs(price_error) / scale)),
        "vega_weighted_iv_mae": float(np.sum(np.abs(iv_error) * weights)),
    }


def sliced_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    slices = []
    for column in ("option_type", "maturity_bucket", "moneyness_bucket", "low_liquidity", "regime"):
        for value, group in frame.groupby(column, observed=True):
            slices.append(
                {"slice": column, "value": str(value), "rows": len(group), **regression_metrics(group)}
            )
    return pd.DataFrame(slices)


def arbitrage_diagnostics(frame: pd.DataFrame, tolerance: float = 1e-6) -> dict[str, int]:
    data = frame.copy()
    is_call = data["option_type"].eq("c")
    lower = np.where(
        is_call,
        np.maximum(
            data["spot"] * np.exp(-data["dividend_yield"] * data["time_to_expiry"])
            - data["strike"] * np.exp(-data["risk_free_rate"] * data["time_to_expiry"]),
            0,
        ),
        np.maximum(
            data["strike"] * np.exp(-data["risk_free_rate"] * data["time_to_expiry"])
            - data["spot"] * np.exp(-data["dividend_yield"] * data["time_to_expiry"]),
            0,
        ),
    )
    upper = np.where(is_call, data["spot"], data["strike"])
    bounds = int(((data["predicted_price"] < lower - tolerance) | (data["predicted_price"] > upper + tolerance)).sum())
    monotonicity = convexity = calendar = 0
    group_cols = ["quote_date", "expiry", "option_type"]
    for (_, _, option_type), group in data.groupby(group_cols, observed=True):
        ordered = group.sort_values("strike")
        diffs = ordered["predicted_price"].diff().dropna()
        monotonicity += int((diffs > tolerance).sum() if option_type == "c" else (diffs < -tolerance).sum())
        if len(ordered) >= 3:
            slopes = np.diff(ordered["predicted_price"]) / np.diff(ordered["strike"])
            convexity += int((np.diff(slopes) < -tolerance).sum())
    for _, group in data.groupby(["quote_date", "option_type", "strike"], observed=True):
        ordered = group.sort_values("time_to_expiry")
        calendar += int((ordered["predicted_price"].diff().dropna() < -tolerance).sum())
    return {
        "intrinsic_or_upper_bound": bounds,
        "strike_monotonicity": monotonicity,
        "strike_convexity": convexity,
        "calendar_consistency": calendar,
    }

