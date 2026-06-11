import pandas as pd

from spy_options.config import load_config
from spy_options.data import generate_synthetic_options, validate_quotes
from spy_options.features import LEAKAGE_COLUMNS, prepare_features


def test_synthetic_data_is_deterministic():
    first = generate_synthetic_options(seed=7, business_days=20)
    second = generate_synthetic_options(seed=7, business_days=20)
    pd.testing.assert_frame_equal(first, second)


def test_invalid_quotes_are_removed():
    raw = generate_synthetic_options(business_days=20)
    _, baseline = validate_quotes(raw, load_config())
    raw.loc[0, "ask"] = raw.loc[0, "bid"] - 1
    cleaned, summary = validate_quotes(raw, load_config())
    assert summary.invalid_rows == baseline.invalid_rows + 1
    assert (cleaned["ask"] >= cleaned["bid"]).all()


def test_feature_set_excludes_price_and_iv_leakage():
    clean, _ = validate_quotes(generate_synthetic_options(business_days=25), load_config())
    prepared, columns = prepare_features(clean, load_config())
    assert not LEAKAGE_COLUMNS.intersection(columns)
    assert {"market_iv", "log_moneyness", "realized_vol_20d"}.issubset(prepared.columns)


def test_lagged_surface_features_do_not_use_current_day():
    config = load_config()
    clean, _ = validate_quotes(generate_synthetic_options(business_days=25), config)
    prepared, _ = prepare_features(clean, config)
    first_date = prepared["quote_date"].min()
    first = prepared[prepared["quote_date"] == first_date]
    assert first["skew_proxy"].isna().all()
    assert first["term_structure_proxy"].isna().all()
