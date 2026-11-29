"""Checks for the cascade mechanics (src/cascade.py) on small hand-made arrays."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.cascade import (REJECTED, cascade_report, cascade_score, pick_cutoff, rule_score, sweep)

# 8 transactions; CatBoost threshold 0.5 catches frauds at rows 0, 1, 2, 3 (row 4 is a missed fraud)
Y = np.array([1, 1, 1, 1, 1, 0, 0, 0])
P2 = np.array([.9, .8, .7, .6, .1, .9, .2, .1])
GATE = np.array([5, 4, 3, 1, 5, 2, 0, 0], float)


def test_pick_cutoff_keeps_target_share_of_catboost_catches():
    assert pick_cutoff(GATE, Y, P2, 0.5, target=0.75) == 3      # rows 0-2: 3 of 4 caught
    assert pick_cutoff(GATE, Y, P2, 0.5, target=1.0) == 1       # needs row 3 too
    assert pick_cutoff(GATE, Y, P2, 0.5, target=0.25) == 5


def test_ties_pass_together():
    gate = np.array([1, 1, 1, 1, 1, 0, 0, 0], float)            # one group holds every catch
    assert pick_cutoff(gate, Y, P2, 0.5, target=0.5) == 1


def test_cascade_score_rejects_below_every_real_score():
    s = cascade_score(GATE, P2, 3)
    assert (s[GATE < 3] == REJECTED).all() and (s[GATE >= 3] == P2[GATE >= 3]).all()


def test_report_counts():
    r = cascade_report(Y, GATE, P2, 0.5, 3)
    assert r["pass_rate"] == 4 / 8
    assert r["gate_recall"] == 4 / 5                            # rows 0, 1, 2, 4
    assert r["recall_kept"] == 3 / 4
    assert r["frauds_caught_alone"] == 4 and r["frauds_caught_cascade"] == 3
    assert r["recall_kept_lo"] < 0.75 < r["recall_kept_hi"]


def test_sweep_is_monotone_and_ends_at_everything():
    s = sweep(Y, GATE, P2, 0.5)
    assert s["pass_rate"].is_monotonic_increasing and s["recall_kept"].is_monotonic_increasing
    assert s["pass_rate"].iloc[-1] == 1 and s["recall_kept"].iloc[-1] == 1


def test_rule_score_puts_international_first_in_variant_a():
    d = pd.DataFrame({"is_new_merchant_for_card": [1, 0], "amt_card_zscore": [3.0, 0.0],
                      "card_txns_1h": [5, 0], "has_error": [1, 0], "card_errors_24h": [0, 0],
                      "is_online": [1, 0], "is_international": [0, 1]})
    assert list(rule_score(d, "B")) == [5, 0]
    assert list(rule_score(d, "A")) == [5, 10]


def test_compiled_logreg_matches_sklearn():
    """The NumPy-only scorer gives the same probabilities as the sklearn pipeline,
    including missing numbers, missing categories and rare (infrequent) levels."""
    from sklearn.linear_model import LogisticRegression
    from src.cascade import compile_logreg, compiled_logreg_score
    from src.modeling import linear_preprocessor

    rng = np.random.default_rng(0)
    n = 3000
    df = pd.DataFrame({
        "amount_signed_log": rng.normal(size=n),
        "card_txns_1h": np.where(rng.random(n) < 0.1, np.nan, rng.poisson(1, n)),
        "use_chip": pd.Categorical(rng.choice(["Swipe", "Chip", "Online"], n)),
        "mcc": pd.Categorical(np.where(rng.random(n) < 0.02, "rare", rng.choice(["5411", "5812"], n))),
    })
    df.loc[rng.random(n) < 0.05, "use_chip"] = np.nan
    y = (rng.random(n) < 0.2).astype(int)
    feats = list(df.columns)
    pre = linear_preprocessor(feats)
    model = LogisticRegression(max_iter=1000).fit(pre.fit_transform(df), y)
    bundle = {"preprocessor": pre, "model": model, "features": feats}

    want = model.predict_proba(pre.transform(df))[:, 1]
    got = compiled_logreg_score(compile_logreg(bundle, df), df)
    assert np.abs(got - want).max() < 1e-9
