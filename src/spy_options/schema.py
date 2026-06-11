from __future__ import annotations

from typing import Final

import pandas as pd


REQUIRED_COLUMNS: Final[tuple[str, ...]] = (
    "quote_datetime",
    "expiry",
    "strike",
    "option_type",
    "spot",
    "bid",
    "ask",
    "volume",
    "open_interest",
    "risk_free_rate",
    "dividend_yield",
)
OPTIONAL_COLUMNS: Final[tuple[str, ...]] = ("vendor_iv", "last_trade_datetime")


def normalize_schema(frame: pd.DataFrame) -> pd.DataFrame:
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    data = frame.copy()
    for column in ("quote_datetime", "expiry", "last_trade_datetime"):
        if column in data:
            data[column] = pd.to_datetime(data[column], utc=True)
    data["option_type"] = data["option_type"].astype(str).str.lower().str[0]
    if not data["option_type"].isin(["c", "p"]).all():
        raise ValueError("option_type must contain only calls/c or puts/p")
    numeric = [
        "strike",
        "spot",
        "bid",
        "ask",
        "volume",
        "open_interest",
        "risk_free_rate",
        "dividend_yield",
        "vendor_iv",
    ]
    for column in numeric:
        if column in data:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    data["quote_date"] = data["quote_datetime"].dt.normalize()
    data["days_to_expiry"] = (
        data["expiry"].dt.normalize() - data["quote_date"]
    ).dt.total_seconds() / 86400.0
    data["time_to_expiry"] = data["days_to_expiry"] / 365.25
    return data

