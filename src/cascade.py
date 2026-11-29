"""Two-stage cascade: a cheap gate (stage 1) in front of the frozen CatBoost (stage 2).

Only transactions that pass the gate are scored by CatBoost. Everything else is
treated as "not fraud" without being scored. The question is how much traffic
the gate can keep away from CatBoost while keeping 95% of the frauds CatBoost
catches on its own.

Three gates, all fixed before looking at validation results (notebook 10):
- R: hand rules, written from the EDA findings (see RULES below);
- T: a depth-3 decision tree trained on the training years (<= 2017);
- L: the existing tuned logistic regression, used unchanged.

Stage 2 is the frozen CatBoost A or B, with its existing validation threshold.
Validation only: the 2019 test year was scored once in notebook 08 and is
never used here.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

RECALL_TARGET = 0.95        # keep >= 95% of the frauds CatBoost alone catches
REJECTED = -1.0             # cascade score of a transaction the gate keeps away from CatBoost

# --------------------------------------------------------------------- R: hand rules
# Written before any validation number was looked at, from the EDA (notebook 01):
# new merchants are 12.8x more likely to be fraud, online is ~62% of fraud, fraud
# comes in bursts, and errors (bad PIN, bad CVV...) precede fraud. Each rule is one
# yes/no question about a feature every model already uses.
RULES = {
    "new_merchant": lambda d: d["is_new_merchant_for_card"] == 1,
    "large_for_card": lambda d: d["amt_card_zscore"] >= 2,        # >= 2 SD above the card's usual amount
    "burst": lambda d: d["card_txns_1h"] >= 2,                   # another transaction on the card in the last hour
    "recent_error": lambda d: (d["has_error"] == 1) | (d["card_errors_24h"] >= 1),
    "online": lambda d: d["is_online"] == 1,
}
GEO_RULE = "international"   # variant A only: is_international, the geography shortcut


def rule_flags(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    """One boolean column per rule (plus `international` for variant A)."""
    flags = {name: rule(df).fillna(False).to_numpy(bool) for name, rule in RULES.items()}
    if variant == "A":
        flags[GEO_RULE] = (df["is_international"] == 1).fillna(False).to_numpy(bool)
    return pd.DataFrame(flags, index=df.index)


def rule_score(df: pd.DataFrame, variant: str) -> np.ndarray:
    """Number of behaviour rules fired (0-5). For variant A the international flag
    comes first: score = 10 * international + rules fired, so every international
    transaction ranks above every domestic one."""
    f = rule_flags(df, variant)
    score = f[list(RULES)].sum(axis=1).to_numpy(np.float64)
    if variant == "A":
        score += 10 * f[GEO_RULE].to_numpy(np.float64)
    return score


# --------------------------------------------------------------------- T: depth-3 tree
def fit_tree_gate(sample: pd.DataFrame, features: list[str], target: str = "is_fraud", seed: int = 0):
    """A depth-3 tree (at most 8 leaves) on an undersampled training frame."""
    from sklearn.tree import DecisionTreeClassifier
    from src.modeling import tree_matrix
    m = DecisionTreeClassifier(max_depth=3, random_state=seed)
    m.fit(tree_matrix(sample, features), sample[target].to_numpy())
    return {"kind": "TreeGate", "features": features, "model": m}


def tree_gate_score(bundle, df: pd.DataFrame) -> np.ndarray:
    from src.modeling import tree_matrix
    return bundle["model"].predict_proba(tree_matrix(df, bundle["features"]))[:, 1]


def tree_gate_rules(bundle) -> str:
    from sklearn.tree import export_text
    return export_text(bundle["model"], feature_names=list(bundle["features"]), decimals=3)


# --------------------------------------------------------------------- L: logistic regression, compiled
def compile_logreg(bundle, df: pd.DataFrame) -> dict:
    """Turn a fitted LogReg bundle (sklearn ColumnTransformer + LogisticRegression)
    into plain arrays, the way a production scorer would: median fill, one scaled
    weight per numeric column and missing indicator, and one lookup table per
    categorical feature (its contribution for each category level). The score is
    then a single dot product plus table lookups, with no pandas or sklearn.

    `df` supplies the categorical dtypes (levels aligned to train in Phase 1).
    The model is additive per feature, so each table is built by changing one
    feature of a base row and measuring the change in the linear score."""
    pre, model, features = bundle["preprocessor"], bundle["model"], bundle["features"]
    w, b = model.coef_.ravel(), float(model.intercept_[0])
    cols = {name: list(c) for name, _, c in pre.transformers_ if name in ("num", "cat")}

    num = pre.named_transformers_["num"]
    imp, sc = num.named_steps["impute"], num.named_steps["scale"]
    c = {"num_cols": cols["num"], "fill": imp.statistics_, "n_num": len(cols["num"]),
         "ind": imp.indicator_.features_ if imp.indicator_ is not None else np.array([], int),
         "wn": w[pre.output_indices_["num"]] / sc.scale_}         # weight per raw (unscaled) column

    def linear(frame):                                            # full linear score via sklearn
        return pre.transform(frame[features]) @ w + b

    base = df[features].iloc[[0]]
    f0 = float(linear(base)[0])
    tables = {}
    for col in cols["cat"]:
        levels = list(df[col].cat.categories)
        probe = base.loc[base.index.repeat(len(levels) + 1)].reset_index(drop=True)
        probe[col] = pd.Categorical(levels + [np.nan], categories=df[col].cat.categories)
        tables[col] = linear(probe) - f0                          # last entry: missing (code -1)
    # Each table is 0 at the base row's level, so the base row's score is
    # offset + its numeric part; the scaler's mean shift and the intercept sit in offset.
    c["tables"] = tables
    c["offset"] = f0 - float(_num_part(c, base)[0])
    return c


def _num_part(c: dict, df: pd.DataFrame) -> np.ndarray:
    v = df[c["num_cols"]].to_numpy(np.float64)
    miss = np.isnan(v)
    v = np.where(miss, c["fill"], v)
    return v @ c["wn"][:c["n_num"]] + miss[:, c["ind"]].astype(np.float64) @ c["wn"][c["n_num"]:]


def compiled_logreg_score(c: dict, df: pd.DataFrame) -> np.ndarray:
    z = c["offset"] + _num_part(c, df)
    for col, table in c["tables"].items():
        z += table[df[col].cat.codes.to_numpy()]                  # code -1 (missing) -> last entry
    return 1.0 / (1.0 + np.exp(-z))


# --------------------------------------------------------------------- cascade mechanics
def caught_alone(y, p2, threshold) -> np.ndarray:
    """Frauds CatBoost alone flags at its frozen threshold."""
    return (np.asarray(y) == 1) & (np.asarray(p2) >= threshold)


def pick_cutoff(gate, y, p2, threshold, target: float = RECALL_TARGET) -> float:
    """The highest gate cutoff (fewest transactions passed) at which the cascade still
    catches >= `target` of the frauds CatBoost alone catches. Pass = gate >= cutoff,
    ties included, so discrete gates (rules, tree leaves) pass whole groups."""
    gate = np.asarray(gate, np.float64)
    caught = caught_alone(y, p2, threshold)
    need = math.ceil(target * caught.sum())
    if need == 0:
        return float(gate.max())
    vals = np.sort(np.unique(gate))[::-1]                    # candidate cutoffs, high -> low
    idx = np.searchsorted(-vals, -gate)                      # position of each row's value in vals
    cum = np.cumsum(np.bincount(idx[caught], minlength=len(vals)))
    return float(vals[np.argmax(cum >= need)])


def cascade_score(gate, p2, cutoff) -> np.ndarray:
    """CatBoost's score where the gate passes, REJECTED (below every real score) elsewhere."""
    return np.where(np.asarray(gate) >= cutoff, np.asarray(p2, np.float64), REJECTED)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval for a proportion k/n."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (mid - half, mid + half)


def cascade_report(y, gate, p2, threshold, cutoff) -> dict:
    """Pass rate, gate recall and recall kept for one gate at one cutoff, plus the
    usual metrics for the cascade and for CatBoost alone."""
    from src.evaluation import evaluate
    y = np.asarray(y)
    passed = np.asarray(gate) >= cutoff
    alone = caught_alone(y, p2, threshold)
    kept = int((alone & passed).sum())
    lo, hi = wilson(kept, int(alone.sum()))
    casc = evaluate(y, cascade_score(gate, p2, cutoff), threshold=threshold)
    solo = evaluate(y, p2, threshold=threshold)
    return {
        "cutoff": cutoff,
        "pass_rate": float(passed.mean()),
        "gate_recall": float(passed[y == 1].mean()),
        "recall_kept": kept / max(int(alone.sum()), 1),
        "recall_kept_lo": lo, "recall_kept_hi": hi,
        "frauds_caught_alone": int(alone.sum()), "frauds_caught_cascade": kept,
        "pr_auc_cascade": casc["pr_auc"], "pr_auc_alone": solo["pr_auc"],
        "recall@precision0.5_cascade": casc["recall@precision0.5"],
        "recall@precision0.5_alone": solo["recall@precision0.5"],
        "precision@threshold_cascade": casc["precision@threshold"],
        "precision@threshold_alone": solo["precision@threshold"],
        "alerts_cascade": casc["alerts@threshold"], "alerts_alone": solo["alerts@threshold"],
    }


def sweep(y, gate, p2, threshold, n_points: int = 200) -> pd.DataFrame:
    """Recall kept vs pass rate over every distinct gate cutoff (sub-sampled to
    about `n_points` for continuous gates)."""
    gate = np.asarray(gate, np.float64)
    caught = caught_alone(y, p2, threshold)
    vals = np.sort(np.unique(gate))[::-1]
    idx = np.searchsorted(-vals, -gate)
    n_at = np.bincount(idx, minlength=len(vals))
    k_at = np.bincount(idx[caught], minlength=len(vals))
    out = pd.DataFrame({"cutoff": vals,
                        "pass_rate": np.cumsum(n_at) / len(gate),
                        "recall_kept": np.cumsum(k_at) / max(caught.sum(), 1)})
    if len(out) > n_points:
        grid = np.unique(np.searchsorted(out["pass_rate"].to_numpy(), np.geomspace(1e-4, 1, n_points)))
        out = out.iloc[np.clip(grid, 0, len(out) - 1)].drop_duplicates()
    return out.reset_index(drop=True)
