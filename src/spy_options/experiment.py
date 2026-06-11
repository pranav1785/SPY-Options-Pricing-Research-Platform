from __future__ import annotations

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd

from .evaluation import arbitrage_diagnostics, regression_metrics, sliced_metrics
from .features import add_baseline_prices
from .models import BucketMedianModel, fit_model
from .types import ExperimentPaths
from .validation import expanding_walk_forward


def create_experiment(root: str | Path = "experiments", run_id: str | None = None) -> ExperimentPaths:
    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = Path(root) / run_id
    paths = ExperimentPaths(
        root=base,
        models=base / "models",
        predictions=base / "predictions",
        metrics=base / "metrics",
        reports=base / "reports",
    )
    for path in paths.__dict__.values():
        Path(path).mkdir(parents=True, exist_ok=True)
    return paths


def _price_predictions(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    result = frame.copy()
    result["predicted_iv"] = result["predicted_iv"].clip(config["iv_floor"], config["iv_cap"])
    return add_baseline_prices(result, "predicted_iv")


def _baseline_predictions(train: pd.DataFrame, valid: pd.DataFrame, config: dict) -> list[pd.DataFrame]:
    outputs: list[pd.DataFrame] = []
    rv_col = f"realized_vol_{max(config['features']['realized_vol_windows'])}d"
    realized = valid.copy()
    fallback = float(train["market_iv"].median())
    realized["predicted_iv"] = realized[rv_col].fillna(fallback)
    realized["model"] = "realized_vol_bs"
    outputs.append(_price_predictions(realized, config))

    bucket = BucketMedianModel().fit(train)
    median = valid.copy()
    median["predicted_iv"] = bucket.predict(valid)
    median["model"] = "bucket_median"
    outputs.append(_price_predictions(median, config))
    return outputs


def train_walk_forward(
    frame: pd.DataFrame,
    feature_columns: list[str],
    config: dict,
    paths: ExperimentPaths,
    model_names: Iterable[str] = ("ridge", "xgboost", "lightgbm"),
) -> pd.DataFrame:
    folds, final_dates = expanding_walk_forward(frame, config)
    predictions: list[pd.DataFrame] = []
    fold_manifest = []
    for fold in folds:
        train = frame[frame["quote_date"].isin(fold.train_dates)]
        valid = frame[frame["quote_date"].isin(fold.validation_dates)]
        fold_manifest.append(
            {
                "fold": fold.fold,
                "train_start": str(min(fold.train_dates)),
                "train_end": str(max(fold.train_dates)),
                "validation_start": str(min(fold.validation_dates)),
                "validation_end": str(max(fold.validation_dates)),
            }
        )
        fold_outputs = _baseline_predictions(train, valid, config)
        for name in model_names:
            fitted = fit_model(name, train, feature_columns, config)
            joblib.dump(fitted, paths.models / f"{name}_fold_{fold.fold}.joblib")
            output = valid.copy()
            output["predicted_iv"] = fitted.predict(valid)
            output["model"] = name
            fold_outputs.append(_price_predictions(output, config))
        for output in fold_outputs:
            output["fold"] = fold.fold
            output["split"] = "validation"
            predictions.append(output)

    # The final test period is scored once after fitting on all earlier dates.
    train = frame[~frame["quote_date"].isin(final_dates)]
    test = frame[frame["quote_date"].isin(final_dates)]
    final_outputs = _baseline_predictions(train, test, config)
    for name in model_names:
        fitted = fit_model(name, train, feature_columns, config)
        joblib.dump(fitted, paths.models / f"{name}_final.joblib")
        output = test.copy()
        output["predicted_iv"] = fitted.predict(test)
        output["model"] = name
        final_outputs.append(_price_predictions(output, config))
    for output in final_outputs:
        output["fold"] = -1
        output["split"] = "test"
        predictions.append(output)

    combined = pd.concat(predictions, ignore_index=True)
    combined.to_parquet(paths.predictions / "predictions.parquet", index=False)
    (paths.root / "folds.json").write_text(json.dumps(fold_manifest, indent=2), encoding="utf-8")
    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "rows": len(frame),
        "features": feature_columns,
        "models": list(model_names),
        "seed": config["seed"],
    }
    (paths.root / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return combined


def evaluate_predictions(predictions: pd.DataFrame, paths: ExperimentPaths) -> pd.DataFrame:
    overall = []
    all_slices = []
    all_arbitrage = []
    for (split, model), group in predictions.groupby(["split", "model"], observed=True):
        overall.append({"split": split, "model": model, "rows": len(group), **regression_metrics(group)})
        slices = sliced_metrics(group)
        slices.insert(0, "model", model)
        slices.insert(0, "split", split)
        all_slices.append(slices)
        all_arbitrage.append(
            {"split": split, "model": model, **arbitrage_diagnostics(group)}
        )
    metrics = pd.DataFrame(overall)
    metrics.to_csv(paths.metrics / "overall.csv", index=False)
    pd.concat(all_slices, ignore_index=True).to_csv(paths.metrics / "slices.csv", index=False)
    pd.DataFrame(all_arbitrage).to_csv(paths.metrics / "arbitrage.csv", index=False)
    return metrics

