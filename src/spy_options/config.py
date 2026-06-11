from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


DEFAULT_CONFIG: dict[str, Any] = {
    "seed": 42,
    "iv_floor": 0.01,
    "iv_cap": 3.0,
    "filters": {
        "min_bid": 0.01,
        "max_relative_spread": 1.0,
        "min_days_to_expiry": 1,
        "max_days_to_expiry": 730,
        "stale_after_minutes": 30,
    },
    "features": {"realized_vol_windows": [5, 10, 20], "return_windows": [1, 5, 20]},
    "validation": {
        "min_train_dates": 40,
        "validation_dates": 10,
        "step_dates": 10,
        "final_test_dates": 10,
    },
    "models": {
        "ridge": {"alpha": 1.0},
        "xgboost": {},
        "lightgbm": {},
    },
}


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    if path is None:
        return deepcopy(DEFAULT_CONFIG)
    with Path(path).open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle) or {}
    return _merge(DEFAULT_CONFIG, loaded)

