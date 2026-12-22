"""Checks for the budget, permutation-test and cost-model code."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from budget import (CHOICES, CLFS, PRIMARY, RULES, bootstrap_curves, budget_curve,  # noqa: E402
                    caught_table, cost_model, matched_test, queue_length)
from temporal import top_caught  # noqa: E402


def fake(perfect=False, shuffles=4, n=100, fails=10, blocks=3):
    rng = np.random.default_rng(1)
    parts = []
    for rep in range(shuffles + 1):
        for b in range(blocks):
            y = np.zeros(n, int)
            y[rng.choice(n, fails, replace=False)] = 1
            good = perfect or rep > 0
            cols = {f"{c}_{r}": (y if good else -y) + rng.random(n) * 0.5
                    for c in CLFS for r in RULES}
            parts.append(pd.DataFrame({"arm": "shuffled" if rep else "time", "repeat": rep,
                                       "block": b, "y": y, **cols}))
    return pd.concat(parts, ignore_index=True)


def test_queue_length_has_no_float_error():
    assert [int(queue_length(b, 100)) for b in CHOICES] == list(range(101))


def test_caught_matches_the_original_queue_code():
    df = fake()
    t = caught_table(df, np.array([0.1]))
    for r in t[t.rule == PRIMARY].itertuples():
        g = df[(df.repeat == r.repeat) & (df.block == r.block)]
        s = g[f"{r.classifier}_{PRIMARY}"].to_numpy()
        assert (r.caught, r.queue) == top_caught(g.y.to_numpy(), s, 100 * r.repeat + r.block)


def test_permutation_p_value_is_the_rank_of_the_real_order():
    test, _ = matched_test(caught_table(fake(shuffles=4), np.array([0.1])))
    assert np.allclose(test.p_one_sided, 1 / 5)      # real order catches none, shuffles all
    test, _ = matched_test(caught_table(fake(perfect=True), np.array([0.1])))
    assert np.allclose(test.p_one_sided, 1.0)        # all tied
    assert test.primary.sum() == 1


def test_perfect_ranking_gives_the_ideal_curve_and_cost():
    df = fake(perfect=True)
    budgets = np.array([0.05, 0.1, 0.5])
    curve = budget_curve(caught_table(df, budgets), bootstrap_curves(df, budgets=budgets, n_boot=50))
    assert np.allclose(curve.recall, np.tile([0.5, 1, 1], 6))
    assert np.allclose(curve.unranked_recall, np.tile(budgets, 6))
    assert np.allclose(curve.recall_lo, curve.recall) and np.allclose(curve.recall_hi, curve.recall)
    cost = cost_model(caught_table(df[df.arm == "time"], CHOICES)).set_index(["classifier", "cost_ratio"])
    # 10% failures: a perfect queue inspects 10% and catches all; inspecting everything
    # breaks even at a cost ratio of 10.
    assert np.isclose(cost.loc[("RF", 50), "net_per_1000"], 50 * 100 - 100)
    assert np.isclose(cost.loc[("RF", 50), "baseline_net_per_1000"], 50 * 100 - 1000)
    assert np.isclose(cost.loc[("RF", 5), "baseline_net_per_1000"], 0)
    assert np.isclose(cost.loc[("RF", 50), "gain_per_1000"], 900)
