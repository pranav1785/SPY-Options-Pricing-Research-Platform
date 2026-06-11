from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class DatasetSummary:
    rows: int
    quote_dates: int
    first_quote: pd.Timestamp
    last_quote: pd.Timestamp
    invalid_rows: int = 0


@dataclass(frozen=True)
class ModelPrediction:
    model: str
    fold: int
    quote_date: pd.Timestamp
    observed_iv: float
    predicted_iv: float
    observed_price: float
    predicted_price: float


@dataclass(frozen=True)
class EvaluationSummary:
    model: str
    rows: int
    metrics: dict[str, float]
    slices: dict[str, Any]
    arbitrage: dict[str, Any]


@dataclass(frozen=True)
class ExperimentPaths:
    root: Path
    models: Path
    predictions: Path
    metrics: Path
    reports: Path

