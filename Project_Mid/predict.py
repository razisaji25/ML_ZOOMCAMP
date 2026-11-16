"""Predict the risk of an injury incident at a mine in the next quarter.

As a module (used by the API):
    from predict import load_model, predict_risk
    bundle = load_model()
    predict_risk(bundle, {"inj_lag1": 0, ..., "state": "WV"})   # -> 0.12

From the command line (builds features from the raw data, latest quarter):
    python predict.py --mine-id 401808
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

import features as F

MODEL_PATH = Path("model") / "model.joblib"


def load_model(path=MODEL_PATH):
    """Load the model and metadata saved by train.py."""
    return joblib.load(path)


def _to_frame(bundle, records):
    """Turn a dict or a list of dicts into a DataFrame in model feature order, and validate it."""
    if isinstance(records, dict):
        records = [records]
    if not records:
        raise ValueError("no data to predict")
    df = pd.DataFrame(records)

    cols, cats = bundle["features"], bundle["categorical"]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"missing features: {', '.join(missing)}")

    nums = [c for c in cols if c not in cats]
    for c in nums:
        converted = pd.to_numeric(df[c], errors="coerce")
        if converted.isna().any():
            raise ValueError(f"feature '{c}' must be a number and cannot be empty")
        df[c] = converted
    for c in cats:
        if df[c].isna().any() or (df[c].astype(str).str.strip() == "").any():
            raise ValueError(f"feature '{c}' cannot be empty")
        df[c] = df[c].astype(str)
    return df[cols]


def predict_risk(bundle, records):
    """Risk between 0 and 1 for one mine (dict) or many mines (list of dicts).
    One dict returns one number, a list returns a list."""
    single = isinstance(records, dict)
    p = bundle["model"].predict_proba(_to_frame(bundle, records))[:, 1]
    return float(p[0]) if single else [float(x) for x in p]


def mine_features(mine_id, data_dir="data"):
    """Features of one mine in the latest quarter of the raw data (dict, year, quarter)."""
    acc, prod, mines = F.load_raw(data_dir)
    rows = F.latest_quarter_rows(F.build_features(acc, prod, mines))
    row = rows[rows.MINE_ID == mine_id]
    if row.empty:
        raise ValueError(f"mine {mine_id} was not found or was not active in the latest quarter "
                         f"({int(rows.CAL_YR.iloc[0])} Q{int(rows.CAL_QTR.iloc[0])})")
    r = row.iloc[0]
    return {c: r[c] for c in F.FEATURES}, int(r.CAL_YR), int(r.CAL_QTR)


def main():
    ap = argparse.ArgumentParser(description="Injury risk for a mine in the next quarter")
    ap.add_argument("--mine-id", required=True, type=int)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()

    try:
        bundle = load_model()
        feats, yr, qtr = mine_features(args.mine_id, args.data_dir)
        risk = predict_risk(bundle, feats)
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"Failed: {e}")
    print(f"Mine {args.mine_id}, data up to {yr} Q{qtr}")
    print(f"Risk of at least one injury next quarter: {risk:.1%}")
    print(f"Injuries in the last 4 quarters: {int(feats['inj_last4'])} | "
          f"quarters since the last injury: {int(feats['qtrs_since_injury'])}")


if __name__ == "__main__":
    main()
