from __future__ import annotations

from pathlib import Path

import pandas as pd


def surface_grid(
    predictions: pd.DataFrame,
    model: str,
    quote_date: str | pd.Timestamp | None = None,
    option_type: str = "c",
) -> pd.DataFrame:
    data = predictions[
        (predictions["model"] == model) & (predictions["option_type"] == option_type)
    ].copy()
    selected = pd.Timestamp(quote_date, tz="UTC") if quote_date else data["quote_date"].max()
    data = data[data["quote_date"] == selected]
    return data.pivot_table(
        index="strike", columns="days_to_expiry", values="predicted_iv", aggfunc="mean"
    ).sort_index()


def create_html_report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    metrics = pd.read_csv(run_dir / "metrics" / "overall.csv")
    arbitrage = pd.read_csv(run_dir / "metrics" / "arbitrage.csv")
    predictions = pd.read_parquet(run_dir / "predictions" / "predictions.parquet")
    test = predictions[predictions["split"] == "test"]
    try:
        import plotly.express as px

        chart = px.scatter(
            test,
            x="market_iv",
            y="predicted_iv",
            color="model",
            facet_col="option_type",
            opacity=0.45,
            title="Observed vs Predicted Implied Volatility",
        ).to_html(full_html=False, include_plotlyjs="cdn")
    except ImportError:
        chart = "<p>Install Plotly to render interactive charts.</p>"
    html = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>SPY Options Research Report</title>
<style>body{{font-family:Arial,sans-serif;margin:2rem;max-width:1200px}}table{{border-collapse:collapse}}
td,th{{padding:.4rem;border:1px solid #ddd}}th{{background:#f3f4f6}}</style></head>
<body><h1>SPY Options Research Report</h1>
<p>Black-Scholes is a European approximation for American-style SPY options. Treat put and
dividend-sensitive diagnostics with care.</p>
<h2>Metrics</h2>{metrics.to_html(index=False, float_format=lambda x: f"{x:.6f}")}
<h2>Static Arbitrage Diagnostics</h2>{arbitrage.to_html(index=False)}
<h2>Prediction Quality</h2>{chart}</body></html>"""
    output = run_dir / "reports" / "report.html"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(html, encoding="utf-8")
    return output

