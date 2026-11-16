"""Train the mine injury risk model (variant A) and save it.

Run from the Project_Mid folder:
    python train.py

Steps: build features -> train on 2010-2021 -> calibrate on 2022-2023 -> measure on 2024 onward.
Output: model/model.joblib and model/metrics.json.
Parameters come from model/final_config.json, a committed copy of the configuration chosen in the
notebook (the notebook itself writes data/final_config.json, which is not in the repository).
"""
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

import features as F
from explain import build_reference

DATA_DIR = Path("data")
MODEL_DIR = Path("model")
SEED = 42


def build_pipeline(cfg):
    """Numeric columns pass through, categorical columns are ordinal-encoded, then gradient boosting."""
    cats = cfg["categorical"]
    nums = [f for f in cfg["features"] if f not in cats]
    pre = ColumnTransformer([
        ("num", "passthrough", nums),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
    ])
    p = cfg["params"]
    clf = HistGradientBoostingClassifier(
        learning_rate=p["lr"], max_leaf_nodes=p["leaves"], max_iter=cfg["n_iter"],
        min_samples_leaf=p["min_leaf"], l2_regularization=p["l2"],
        categorical_features=[False] * len(nums) + [True] * len(cats),
        early_stopping=False, random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)]), nums + cats


def recall_at_top(y, p, frac):
    k = int(round(len(y) * frac))
    top = np.argsort(-p)[:k]
    return y[top].sum() / y.sum()


def main():
    cfg = json.loads((MODEL_DIR / "final_config.json").read_text())
    assert cfg["calibration"] == "sigmoid", "train.py only handles sigmoid calibration"
    assert cfg["features"] == F.FEATURES, "feature list in the config differs from features.py"

    print("Reading data and building features ...")
    acc, prod, mines = F.load_raw(DATA_DIR)
    table = F.make_model_table(F.build_features(acc, prod, mines))
    tr, va, te = (table[table.split == s] for s in ("train", "valid", "test"))
    print(f"  train {len(tr):,} | validation {len(va):,} | test {len(te):,}")

    pipe, cols = build_pipeline(cfg)
    pipe.fit(tr[cols], tr.target_next)
    model = CalibratedClassifierCV(FrozenEstimator(pipe), method="sigmoid").fit(
        va[cols], va.target_next)

    metrics = {}
    for name, d in (("valid", va), ("test", te)):
        y = d.target_next.to_numpy()
        p = model.predict_proba(d[cols])[:, 1]
        metrics[name] = {
            "rows": int(len(d)), "base_rate": float(y.mean()),
            "roc_auc": float(roc_auc_score(y, p)),
            "pr_auc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "recall_top10": float(recall_at_top(y, p, 0.10)),
        }
        print(f"  {name:5s} ROC-AUC {metrics[name]['roc_auc']:.4f} | PR-AUC {metrics[name]['pr_auc']:.4f}"
              f" | recall top 10% {metrics[name]['recall_top10']:.3f} | Brier {metrics[name]['brier']:.4f}")

    # Risk-level cutoffs and reference statistics come from the VALIDATION data, not the test data.
    reference = build_reference(va, model.predict_proba(va[cols])[:, 1])
    lv = reference["levels"]
    p_te = model.predict_proba(te[cols])[:, 1]
    level = np.where(p_te >= lv["high"], "high", np.where(p_te >= lv["medium"], "medium", "low"))
    level_rates = {k: float(te.target_next.to_numpy()[level == k].mean()) for k in ("high", "medium", "low")}
    metrics["test"]["level_rates"] = level_rates
    metrics["test"]["level_shares"] = {k: float((level == k).mean()) for k in level_rates}
    print("  risk levels on test data (share of mines, actual injury rate):",
          {k: (round(metrics["test"]["level_shares"][k], 3), round(v, 3)) for k, v in level_rates.items()})

    MODEL_DIR.mkdir(exist_ok=True)
    last_year = int(table.CAL_YR.max())
    joblib.dump({"model": model, "features": cols, "categorical": cfg["categorical"],
                 "reference": reference, "level_rates": level_rates,
                 "data_last_quarter": [last_year, int(table[table.CAL_YR == last_year].CAL_QTR.max())]},
                MODEL_DIR / "model.joblib")
    (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=1))
    print(f"Saved: {MODEL_DIR / 'model.joblib'} ({(MODEL_DIR / 'model.joblib').stat().st_size / 1e3:.0f} KB)")

    ref = cfg["metrics"]
    print("\nComparison with the notebook (test):")
    for k_nb, k_new in (("test_roc_auc", "roc_auc"), ("test_pr_auc", "pr_auc"), ("test_recall_top10", "recall_top10")):
        print(f"  {k_new:13s} notebook {ref[k_nb]:.4f} | train.py {metrics['test'][k_new]:.4f}"
              f" | difference {abs(ref[k_nb] - metrics['test'][k_new]):.5f}")


if __name__ == "__main__":
    main()
