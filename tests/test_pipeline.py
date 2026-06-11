from pathlib import Path

import pandas as pd

from spy_options.config import load_config
from spy_options.data import generate_synthetic_options, validate_quotes
from spy_options.experiment import create_experiment, evaluate_predictions, train_walk_forward
from spy_options.features import prepare_features


def test_end_to_end_ridge_pipeline(tmp_path: Path):
    config = load_config()
    config["validation"].update(
        {"min_train_dates": 25, "validation_dates": 5, "step_dates": 10, "final_test_dates": 5}
    )
    clean, _ = validate_quotes(generate_synthetic_options(business_days=45), config)
    prepared, features = prepare_features(clean, config)
    paths = create_experiment(tmp_path, "test-run")
    predictions = train_walk_forward(prepared, features, config, paths, ["ridge"])
    metrics = evaluate_predictions(predictions, paths)
    assert {"realized_vol_bs", "bucket_median", "ridge"}.issubset(predictions["model"].unique())
    assert set(predictions["split"]) == {"validation", "test"}
    assert paths.predictions.joinpath("predictions.parquet").exists()
    assert not metrics.empty
    assert pd.read_csv(paths.metrics / "arbitrage.csv").shape[0] == 6

