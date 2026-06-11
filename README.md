# SPY Options Pricing Research Platform

A reproducible research platform for learning SPY implied-volatility surfaces from historical
option chains. It implements dividend-adjusted Black-Scholes pricing and Greeks, leakage-safe
features, expanding-window validation, boosted-tree adapters, error slicing, and static-arbitrage
diagnostics.

> SPY options are American-style. Black-Scholes is used as a transparent European approximation;
> early exercise can matter for puts and around dividends.

## Quick start

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[all]"

spy-options generate-sample --days 90
spy-options ingest data/raw/synthetic_spy_options.parquet
spy-options prepare
spy-options train --run-id demo
spy-options evaluate experiments/demo
spy-options report experiments/demo
```

For a lightweight smoke run without optional boosted libraries:

```powershell
spy-options train --run-id smoke --models ridge
```

## Data contract

CSV and Parquet adapters accept:

| Column | Meaning |
|---|---|
| `quote_datetime` | UTC quote timestamp |
| `expiry` | Contract expiry |
| `strike` | Positive strike |
| `option_type` | `c`/`call` or `p`/`put` |
| `spot` | Underlying SPY price |
| `bid`, `ask` | Option quote |
| `volume`, `open_interest` | Liquidity fields |
| `risk_free_rate` | Continuously compounded decimal rate |
| `dividend_yield` | Continuous decimal yield |
| `vendor_iv` | Optional comparison-only IV |
| `last_trade_datetime` | Optional stale-quote check |

Licensed market history is intentionally not included. Put private source files under
`data/raw/`; the ingestion command normalizes either CSV or Parquet into the internal schema.

## Methodology

- Market IV is solved from the cleaned quote midpoint.
- Same-row bid, ask, midpoint, market IV, and vendor IV are excluded from model features.
- Cross-sectional skew and level proxies are lagged one quote date.
- Realized volatility and returns use only current/prior underlying observations.
- Walk-forward preprocessing is fitted within each training fold.
- The final configured date window is held out and scored once.
- Predictions are clipped to configured positive IV bounds before conversion to prices and Greeks.
- Static-arbitrage checks report bounds, strike monotonicity, strike convexity, and calendar
  consistency violations. They do not alter predictions.

## Project layout

```text
configs/                 Reproducible experiment settings
src/spy_options/         Pricing, data, features, models, evaluation, CLI
notebooks/               Data-quality and model/surface research notebooks
tests/                   Numerical, leakage, validation, and pipeline tests
data/                    Local/generated data (ignored)
experiments/             Versioned run artifacts (ignored)
```

## Research cautions

Synthetic data proves the pipeline, not trading performance. Real-data studies should account for
corporate actions, quote synchronization, survivorship, exchange calendars, transaction costs,
American exercise, and vendor-specific quote/IV conventions.

