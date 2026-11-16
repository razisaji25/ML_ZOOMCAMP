"""Explain a risk score: risk level, which feature groups push the score, and how the mine
compares with other active mines.

This explains how the MODEL computes the score. It is not a causal claim: changing one factor
on site will not necessarily change the risk by the amount shown here.

From the command line:
    python explain.py --mine-id 401808
"""
import argparse

import numpy as np

import features as F
from predict import _to_frame, load_model, mine_features, predict_risk

# Feature groups used for the explanation. Features inside one group are strongly correlated
# (for example inj_last4 and inj_last8), so they are explained together.
GROUPS = {
    "Injury history": [f"inj_lag{k}" for k in range(1, 8)] + [
        "n_injuries", "inj_last4", "inj_last8", "serious_last4", "qtrs_since_injury", "inj_rate_last4"],
    "Size and workload": [
        "log_hours", "log_employees", "log_production", "hours_last4", "hours_change", "n_subunits"],
    "Mine profile": ["coal_metal", "mine_type", "state", "quarter_of_year", "qtrs_reported"],
}

# Numbers shown in plain units so a safety team can read them: (feature, label, back-transform)
HIGHLIGHTS = [
    ("inj_last4", "Injuries in the last 4 quarters", None),
    ("inj_last8", "Injuries in the last 8 quarters", None),
    ("serious_last4", "Serious injuries (fatal, permanent disability, days lost) in the last 4 quarters", None),
    ("qtrs_since_injury", "Quarters since the last injury (99 = none on record)", None),
    ("log_hours", "Hours worked this quarter", np.expm1),
    ("log_employees", "Number of employees", np.expm1),
]

LEVEL_TEXT = {
    "high": "top 10% of scores among active mines",
    "medium": "between the 70th and 90th percentile of scores",
    "low": "below the 70th percentile of scores",
}

NOTE = ("This explains how the model computes the score and shows association, not cause and effect. "
        "The score is driven mostly by injury history and mine size. Compliance and environmental "
        "data were tested and left out because they did not improve accuracy.")


def build_reference(valid_df, scores):
    """Reference statistics and risk-level cutoffs, computed on the VALIDATION data only."""
    ref = {"features": {}, "levels": {
        "medium": float(np.quantile(scores, 0.70)), "high": float(np.quantile(scores, 0.90))}}
    for c in F.NUM_FEATURES:
        v = valid_df[c].to_numpy(float)
        ref["features"][c] = {"median": float(np.median(v)), "mean": float(v.mean()),
                              "pct": np.quantile(v, np.linspace(0, 1, 101)).tolist()}
    for c in F.CAT_FEATURES:
        ref["features"][c] = {"mode": str(valid_df[c].mode().iloc[0])}
    return ref


def risk_level(bundle, risk):
    lv = bundle["reference"]["levels"]
    return "high" if risk >= lv["high"] else "medium" if risk >= lv["medium"] else "low"


def _percentile(bundle, feature, value):
    """Share of active mines (validation data) whose value is below `value`, in percent."""
    pct = np.asarray(bundle["reference"]["features"][feature]["pct"])  # 101 points: percentiles 0..100
    return float(min(np.searchsorted(pct, value, side="left"), 100))


def explain(bundle, record):
    """Full explanation for one mine (a dict with the 24 features)."""
    frame = _to_frame(bundle, record)
    risk = predict_risk(bundle, record)
    reference = bundle["reference"]["features"]

    # Replace one group at a time with typical values and see how much the score changes.
    groups = []
    for name, cols in GROUPS.items():
        alt = frame.copy()
        for c in cols:
            alt[c] = reference[c]["mode"] if c in F.CAT_FEATURES else reference[c]["median"]
        typical = float(bundle["model"].predict_proba(alt[bundle["features"]])[:, 1][0])
        groups.append({"group": name, "effect": risk - typical, "risk_if_typical": typical})
    groups.sort(key=lambda g: -abs(g["effect"]))

    highlights = []
    for feat, label, conv in HIGHLIGHTS:
        raw = float(frame[feat].iloc[0])
        stats = reference[feat]
        shown = float(conv(raw)) if conv else raw
        mean = float(conv(stats["mean"])) if conv else stats["mean"]
        highlights.append({"feature": feat, "label": label, "value": shown, "average": mean,
                           "higher_than_pct": _percentile(bundle, feat, raw)})

    level = risk_level(bundle, risk)
    return {"risk": risk, "level": level, "level_definition": LEVEL_TEXT[level],
            "level_actual_rate": bundle.get("level_rates", {}).get(level),
            "factor_groups": groups, "highlights": highlights, "note": NOTE}


def format_text(e):
    out = [f"Risk of at least one injury next quarter: {e['risk']:.1%}  "
           f"({e['level'].upper()} level: {e['level_definition']})"]
    if e["level_actual_rate"] is not None:
        out.append(f"On the test data, {e['level_actual_rate']:.0%} of mines at this level had an injury.")
    out.append("\nEffect of each factor group on the score, compared with a typical active mine")
    out.append("(plus = raises the score, minus = lowers it; do not add them up, the factors depend on each other):")
    for g in e["factor_groups"]:
        out.append(f"  {g['group']:20s} {g['effect']*100:+.1f} percentage points")
    out.append("\nThis mine compared with other active mines:")
    for h in e["highlights"]:
        out.append(f"  {h['label']}: {h['value']:,.0f} (average {h['average']:,.1f}, "
                   f"higher than {h['higher_than_pct']:.0f}% of mines)")
    out.append("\n" + e["note"])
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description="Risk score and explanation for one mine")
    ap.add_argument("--mine-id", required=True, type=int)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    try:
        bundle = load_model()
        feats, yr, qtr = mine_features(args.mine_id, args.data_dir)
        e = explain(bundle, feats)
    except (ValueError, FileNotFoundError) as err:
        raise SystemExit(f"Failed: {err}")
    print(f"Mine {args.mine_id}, data up to {yr} Q{qtr}\n")
    print(format_text(e))


if __name__ == "__main__":
    main()
