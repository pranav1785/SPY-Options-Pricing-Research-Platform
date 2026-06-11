from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd
import typer

from .config import load_config
from .data import generate_synthetic_options, read_table, validate_quotes, write_table
from .experiment import create_experiment, evaluate_predictions, train_walk_forward
from .features import prepare_features
from .reporting import create_html_report

app = typer.Typer(no_args_is_help=True, help="SPY options pricing research platform.")


@app.command("generate-sample")
def generate_sample(
    output: Path = typer.Option(Path("data/raw/synthetic_spy_options.parquet")),
    days: int = typer.Option(90, min=20),
    seed: int = typer.Option(42),
) -> None:
    path = write_table(generate_synthetic_options(seed=seed, business_days=days), output)
    typer.echo(f"Wrote {path}")


@app.command()
def ingest(
    input_path: Path,
    output: Path = typer.Option(Path("data/processed/clean_options.parquet")),
    config: Optional[Path] = typer.Option(Path("configs/default.yaml")),
) -> None:
    cleaned, summary = validate_quotes(read_table(input_path), load_config(config))
    write_table(cleaned, output)
    typer.echo(json.dumps(summary.__dict__, default=str, indent=2))


@app.command()
def prepare(
    input_path: Path = typer.Option(Path("data/processed/clean_options.parquet")),
    output: Path = typer.Option(Path("data/processed/features.parquet")),
    config: Optional[Path] = typer.Option(Path("configs/default.yaml")),
) -> None:
    features, columns = prepare_features(read_table(input_path), load_config(config))
    write_table(features, output)
    output.with_suffix(".features.json").write_text(json.dumps(columns, indent=2), encoding="utf-8")
    typer.echo(f"Wrote {len(features)} rows and {len(columns)} features")


@app.command()
def train(
    input_path: Path = typer.Option(Path("data/processed/features.parquet")),
    experiment_root: Path = typer.Option(Path("experiments")),
    run_id: Optional[str] = typer.Option(None),
    models: str = typer.Option("ridge,xgboost,lightgbm"),
    config: Optional[Path] = typer.Option(Path("configs/default.yaml")),
) -> None:
    cfg = load_config(config)
    frame = read_table(input_path)
    feature_file = input_path.with_suffix(".features.json")
    columns = json.loads(feature_file.read_text(encoding="utf-8"))
    paths = create_experiment(experiment_root, run_id)
    selected = [name.strip() for name in models.split(",") if name.strip()]
    predictions = train_walk_forward(frame, columns, cfg, paths, selected)
    typer.echo(f"Wrote {len(predictions)} predictions to {paths.root}")


@app.command()
def evaluate(run_dir: Path) -> None:
    paths = create_experiment(run_dir.parent, run_dir.name)
    predictions = pd.read_parquet(paths.predictions / "predictions.parquet")
    metrics = evaluate_predictions(predictions, paths)
    typer.echo(metrics.to_string(index=False))


@app.command()
def report(run_dir: Path) -> None:
    typer.echo(str(create_html_report(run_dir)))


if __name__ == "__main__":
    app()

