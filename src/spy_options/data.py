from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .pricing import OptionContract, black_scholes
from .schema import normalize_schema
from .types import DatasetSummary


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError("Input must be CSV or Parquet")


def write_table(frame: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.to_parquet(path, index=False)
    return path


def validate_quotes(frame: pd.DataFrame, config: dict) -> tuple[pd.DataFrame, DatasetSummary]:
    data = normalize_schema(frame)
    filters = config["filters"]
    data["mid_price"] = (data["bid"] + data["ask"]) / 2.0
    data["spread"] = data["ask"] - data["bid"]
    data["relative_spread"] = data["spread"] / data["mid_price"].clip(lower=1e-9)
    data["low_liquidity"] = (
        (data["volume"].fillna(0) <= 0)
        | (data["open_interest"].fillna(0) <= 10)
        | (data["relative_spread"] > 0.25)
    )
    valid = (
        data["strike"].gt(0)
        & data["spot"].gt(0)
        & data["bid"].ge(filters["min_bid"])
        & data["ask"].ge(data["bid"])
        & data["relative_spread"].le(filters["max_relative_spread"])
        & data["days_to_expiry"].between(
            filters["min_days_to_expiry"], filters["max_days_to_expiry"]
        )
    )
    if "last_trade_datetime" in data:
        age = (data["quote_datetime"] - data["last_trade_datetime"]).dt.total_seconds() / 60
        valid &= age.le(filters["stale_after_minutes"]) | age.isna()
    cleaned = data.loc[valid].copy()
    summary = DatasetSummary(
        rows=len(cleaned),
        quote_dates=cleaned["quote_date"].nunique(),
        first_quote=cleaned["quote_date"].min(),
        last_quote=cleaned["quote_date"].max(),
        invalid_rows=int((~valid).sum()),
    )
    return cleaned, summary


def generate_synthetic_options(
    seed: int = 42,
    business_days: int = 90,
    start: str = "2024-01-02",
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=business_days, tz="UTC")
    returns = rng.normal(0.00025, 0.011, len(dates))
    spots = 470.0 * np.exp(np.cumsum(returns))
    rows: list[dict] = []
    maturities = [14, 30, 60, 120]
    moneyness = np.array([0.85, 0.925, 1.0, 1.075, 1.15])
    for i, (date, spot) in enumerate(zip(dates, spots, strict=True)):
        regime = 0 if i < business_days / 3 else (1 if i < 2 * business_days / 3 else 2)
        regime_add = [0.0, 0.055, 0.12][regime]
        for dte in maturities:
            expiry = date + pd.Timedelta(days=dte)
            for ratio in moneyness:
                strike = round(spot * ratio)
                log_m = np.log(strike / spot)
                base_iv = 0.17 + regime_add + 0.32 * log_m**2 - 0.16 * log_m
                term = 0.025 * np.sqrt(dte / 365.25)
                for option_type in ("c", "p"):
                    iv = max(0.06, base_iv + term + rng.normal(0, 0.003))
                    contract = OptionContract(spot, strike, dte / 365.25, 0.045, 0.013, option_type)
                    fair = black_scholes(contract, iv).price
                    spread = max(0.04, 0.018 * fair + 0.02)
                    mid = max(0.01, fair + rng.normal(0, spread * 0.06))
                    rows.append(
                        {
                            "quote_datetime": date + pd.Timedelta(hours=20),
                            "last_trade_datetime": date + pd.Timedelta(hours=19, minutes=55),
                            "expiry": expiry,
                            "strike": float(strike),
                            "option_type": option_type,
                            "spot": float(spot),
                            "bid": max(0.01, mid - spread / 2),
                            "ask": mid + spread / 2,
                            "volume": int(rng.integers(1, 2500)),
                            "open_interest": int(rng.integers(20, 25000)),
                            "risk_free_rate": 0.045,
                            "dividend_yield": 0.013,
                            "vendor_iv": iv + rng.normal(0, 0.0015),
                            "regime_truth": ["low", "medium", "high"][regime],
                        }
                    )
    return pd.DataFrame(rows)

