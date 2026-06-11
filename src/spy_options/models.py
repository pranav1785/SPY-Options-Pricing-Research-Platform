from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class FittedModel:
    name: str
    estimator: Any
    feature_columns: list[str]
    medians: pd.Series

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        x = frame[self.feature_columns].fillna(self.medians)
        return np.asarray(self.estimator.predict(x), dtype=float)


class BucketMedianModel:
    def fit(self, frame: pd.DataFrame) -> "BucketMedianModel":
        self.global_median = float(frame["market_iv"].median())
        self.lookup = frame.groupby(
            ["option_type", "moneyness_bucket", "maturity_bucket"], observed=True
        )["market_iv"].median()
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        values = [
            self.lookup.get((r.option_type, r.moneyness_bucket, r.maturity_bucket), self.global_median)
            for r in frame.itertuples()
        ]
        return np.asarray(values, dtype=float)


def fit_model(name: str, train: pd.DataFrame, features: list[str], config: dict) -> FittedModel:
    medians = train[features].median(numeric_only=True).reindex(features).fillna(0.0)
    x = train[features].fillna(medians)
    y = train["market_iv"].to_numpy()
    if name == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        estimator = make_pipeline(StandardScaler(), Ridge(**config["models"]["ridge"]))
    elif name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise RuntimeError("Install the 'boosted' extra to use XGBoost") from exc
        estimator = XGBRegressor(
            random_state=config["seed"], n_jobs=1, **config["models"]["xgboost"]
        )
    elif name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise RuntimeError("Install the 'boosted' extra to use LightGBM") from exc
        estimator = LGBMRegressor(
            random_state=config["seed"], n_jobs=1, verbose=-1, **config["models"]["lightgbm"]
        )
    else:
        raise ValueError(f"Unknown model: {name}")
    estimator.fit(x, y)
    return FittedModel(name, estimator, features, medians)

