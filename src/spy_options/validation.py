from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class WalkForwardFold:
    fold: int
    train_dates: tuple[pd.Timestamp, ...]
    validation_dates: tuple[pd.Timestamp, ...]


def expanding_walk_forward(frame: pd.DataFrame, config: dict) -> tuple[list[WalkForwardFold], set]:
    dates = list(pd.Series(frame["quote_date"].unique()).sort_values())
    settings = config["validation"]
    final_count = settings["final_test_dates"]
    minimum = settings["min_train_dates"] + settings["validation_dates"] + final_count
    if len(dates) < minimum:
        raise ValueError(
            f"Need at least {minimum} quote dates for the configured train, validation, "
            f"and final-test windows; received {len(dates)}"
        )
    development, final_dates = dates[:-final_count], set(dates[-final_count:])
    folds: list[WalkForwardFold] = []
    train_end = settings["min_train_dates"]
    fold_id = 0
    while train_end + settings["validation_dates"] <= len(development):
        valid_end = train_end + settings["validation_dates"]
        folds.append(
            WalkForwardFold(
                fold=fold_id,
                train_dates=tuple(development[:train_end]),
                validation_dates=tuple(development[train_end:valid_end]),
            )
        )
        fold_id += 1
        train_end += settings["step_dates"]
    if not folds:
        raise ValueError("Validation configuration produced no folds")
    return folds, final_dates
