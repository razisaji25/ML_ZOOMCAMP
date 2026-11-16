"""Build mine injury risk features from the raw MSHA data.

One row = one mine in one quarter. Every feature only uses information up to the end of
quarter t. The target (whether an injury happens in quarter t+1) is kept in its own column,
target_next, and is never used to build a feature.

The logic matches section 8 of the notebook. It is shared by train.py and predict.py so the
features are computed exactly the same way when training and when predicting.
"""
from pathlib import Path

import numpy as np
import pandas as pd

READ = dict(sep="|", encoding="latin-1", low_memory=False)
KEYS = ["MINE_ID", "CAL_YR", "CAL_QTR"]

INJURY_CODES = ["01", "02", "03", "04", "05", "06"]  # all injuries
SERIOUS_CODES = ["01", "02", "03", "04"]             # fatal, permanent disability, days lost

NUM_FEATURES = (
    [f"inj_lag{k}" for k in range(1, 8)]
    + ["n_injuries", "inj_last4", "inj_last8", "serious_last4", "qtrs_since_injury",
       "log_hours", "log_employees", "log_production", "hours_last4", "hours_change",
       "inj_rate_last4", "n_subunits", "qtrs_reported", "quarter_of_year"]
)
CAT_FEATURES = ["coal_metal", "mine_type", "state"]
FEATURES = NUM_FEATURES + CAT_FEATURES


def load_raw(data_dir="data"):
    """Read the three raw files that are needed. Returns (accidents, production, mines)."""
    d = Path(data_dir)
    acc = pd.read_csv(d / "Accidents.txt", **READ, usecols=[
        "MINE_ID", "CAL_YR", "CAL_QTR", "DEGREE_INJURY_CD"])
    prod = pd.read_csv(d / "MinesProdQuarterly.txt", **READ, usecols=[
        "MINE_ID", "SUBUNIT_CD", "CAL_YR", "CAL_QTR",
        "AVG_EMPLOYEE_CNT", "HOURS_WORKED", "COAL_PRODUCTION"])
    mines = pd.read_csv(d / "Mines.txt", **READ, usecols=[
        "MINE_ID", "COAL_METAL_IND", "CURRENT_MINE_TYPE", "STATE"])
    return acc, prod, mines


def build_panel(acc, prod):
    """Combine production, hours worked and injury counts per mine-quarter, plus target_next."""
    pq = (prod.groupby(KEYS, as_index=False)
              .agg(hours=("HOURS_WORKED", "sum"),
                   employees=("AVG_EMPLOYEE_CNT", "sum"),
                   production=("COAL_PRODUCTION", "sum"),
                   n_subunits=("SUBUNIT_CD", "nunique")))

    inj_q = (acc[acc.DEGREE_INJURY_CD.isin(INJURY_CODES)]
             .groupby(KEYS).size().rename("n_injuries").reset_index())
    panel = pq.merge(inj_q, how="left", on=KEYS)
    panel["n_injuries"] = panel.n_injuries.fillna(0).astype(int)
    panel["has_injury"] = (panel.n_injuries > 0).astype(int)

    # running quarter index so a quarter can be shifted easily
    panel["q"] = panel.CAL_YR * 4 + panel.CAL_QTR - 1
    nxt = (panel[["MINE_ID", "q", "has_injury"]]
           .assign(q=lambda d: d.q - 1)
           .rename(columns={"has_injury": "target_next"}))
    return panel.merge(nxt, how="left", on=["MINE_ID", "q"])


def build_features(acc, prod, mines):
    """Compute all features. Every mine-quarter is returned, including the latest quarter
    (target_next is empty there) because that is the quarter used for real predictions."""
    panel = build_panel(acc, prod)

    ser_q = (acc[acc.DEGREE_INJURY_CD.isin(SERIOUS_CODES)]
             .groupby(KEYS).size().rename("n_serious").reset_index())
    feat = panel.merge(ser_q, how="left", on=KEYS)
    feat["n_serious"] = feat.n_serious.fillna(0).astype(int)
    feat = feat.sort_values(["MINE_ID", "q"]).reset_index(drop=True)

    # helper table to look up the value k quarters earlier for the same mine
    by_mine_q = feat.set_index(["MINE_ID", "q"])

    def lag(col, k):
        idx = pd.MultiIndex.from_arrays([feat.MINE_ID.to_numpy(), (feat.q - k).to_numpy()])
        return by_mine_q[col].reindex(idx).to_numpy()

    # a quarter with no row (mine did not report) counts as 0
    for k in range(1, 8):
        feat[f"inj_lag{k}"] = np.nan_to_num(lag("n_injuries", k))

    feat["inj_last4"] = feat[["n_injuries"] + [f"inj_lag{k}" for k in range(1, 4)]].sum(axis=1)
    feat["inj_last8"] = feat[["n_injuries"] + [f"inj_lag{k}" for k in range(1, 8)]].sum(axis=1)
    feat["serious_last4"] = feat.n_serious + sum(np.nan_to_num(lag("n_serious", k)) for k in range(1, 4))
    feat["hours_last4"] = feat.hours + sum(np.nan_to_num(lag("hours", k)) for k in range(1, 4))
    feat["inj_rate_last4"] = np.where(feat.hours_last4 > 0,
                                      feat.inj_last4 / feat.hours_last4 * 200_000, 0.0)

    # quarters since the last injury (99 = no injury in the data)
    last_inj_q = feat.q.where(feat.has_injury == 1).groupby(feat.MINE_ID).ffill()
    feat["qtrs_since_injury"] = (feat.q - last_inj_q).fillna(99)

    feat["qtrs_reported"] = feat.groupby("MINE_ID").cumcount()
    feat["log_hours"] = np.log1p(feat.hours)
    feat["log_employees"] = np.log1p(feat.employees)
    feat["log_production"] = np.log1p(feat.production.fillna(0))
    feat["hours_change"] = feat.log_hours - np.log1p(np.nan_to_num(lag("hours", 1)))
    feat["quarter_of_year"] = feat.CAL_QTR

    # near-constant mine profile (CURRENT_MINE_STATUS is deliberately not used)
    static = mines[["MINE_ID", "COAL_METAL_IND", "CURRENT_MINE_TYPE", "STATE"]].rename(
        columns={"COAL_METAL_IND": "coal_metal", "CURRENT_MINE_TYPE": "mine_type", "STATE": "state"})
    return feat.merge(static, how="left", on="MINE_ID")


def make_model_table(feat):
    """Rows for training and evaluation: has a target, active mine (hours > 0), year >= 2010.
    Time split: train 2010-2021, validation 2022-2023, test 2024 onward."""
    df = feat[feat.target_next.notna() & (feat.hours > 0) & (feat.CAL_YR >= 2010)].copy()
    df["target_next"] = df.target_next.astype(int)
    df["split"] = np.select([df.CAL_YR <= 2021, df.CAL_YR <= 2023], ["train", "valid"], default="test")
    return df


def latest_quarter_rows(feat):
    """Rows of the latest quarter in the data, for active mines.
    These are the rows scored for the next quarter."""
    last_q = feat.q.max()
    return feat[(feat.q == last_q) & (feat.hours > 0)].copy()


if __name__ == "__main__":
    acc, prod, mines = load_raw()
    feat = build_features(acc, prod, mines)
    table = make_model_table(feat)
    print("all mine-quarters:", f"{len(feat):,}")
    print("model rows         :", f"{len(table):,}")
    print(table.groupby("split").target_next.agg(["size", "mean"]).round(4))
