"""Matched-control test, budget curves with confidence intervals, and cost model.

Reads results/matched_scores.csv.gz (from matched.py) and writes
  results/matched_test.csv    time order against the matched shuffles, 10% queue
  results/budget_curve.csv    failures caught at budgets from 1% to 50%
  results/cost_model.csv      net value of a queue whose size is chosen on past blocks
  figures/secom_matched_control, secom_budget_curve, secom_cost_model

A budget is applied to each block separately, as in temporal.py. Bootstrap intervals
resample units within each block, failures and passes separately, with the fitted models
held fixed. They cover the luck of which units were tested, not of model training.

Run from the repository root:  python src/budget.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import (BUDGET, CLF_LONG, CLFS, COLOR, MARKER, NEUTRAL, RESULTS, TEXT, TEXT2,
                      TRAIN_C, VAL_C, queue_order, save)
from temporal import RULES

PRIMARY = "recall10"
BUDGETS = np.arange(1, 51) / 100
CHOICES = np.arange(0, 101) / 100       # budgets the cost model may choose, 0% to 100%
COST_RATIOS = np.arange(1, 101)         # cost of a missed failure / cost of one inspection
N_BOOT = 2000


def queue_length(budget, n):
    """floor(budget * n), safe against floating-point error such as 0.29 * 100."""
    return np.floor(np.asarray(budget) * n + 1e-9).astype(int)


def caught_by_length(y, scores, seed):
    """caught[k] = failures among the k highest-ranked units, for k = 0..n."""
    return np.concatenate([[0], np.cumsum(y[queue_order(scores, seed)])])


def caught_table(df, budgets):
    """Failures caught per arm, repeat, block, rule, classifier and budget."""
    rows = []
    for (arm, rep, block), g in df.groupby(["arm", "repeat", "block"]):
        y, k = g.y.to_numpy(), queue_length(budgets, len(g))
        for rule in RULES:
            for clf in CLFS:
                c = caught_by_length(y, g[f"{clf}_{rule}"].to_numpy(), 100 * rep + block)
                rows.append(pd.DataFrame({
                    "arm": arm, "repeat": rep, "block": block, "rule": rule,
                    "classifier": clf, "budget": budgets, "queue": k, "caught": c[k],
                    "n": len(y), "failures": y.sum()}))
    return pd.concat(rows, ignore_index=True)


def matched_test(table):
    """One-sided permutation test that time order catches fewer than the shuffles."""
    t = table[np.isclose(table.budget, BUDGET)]
    tot = t.groupby(["rule", "classifier", "arm", "repeat"]).caught.sum().reset_index()
    mean = tot.groupby(["rule", "arm", "repeat"]).caught.mean().reset_index()
    tot = pd.concat([mean.assign(classifier="Mean of five"), tot], ignore_index=True)
    rows = []
    for (rule, clf), g in tot.groupby(["rule", "classifier"], sort=False):
        real = g[g.arm == "time"].caught.item()
        shuf = g[g.arm == "shuffled"].caught.to_numpy()
        rows.append({"rule": rule, "classifier": clf, "time": real,
                     "shuffled_mean": shuf.mean(), "shuffled_min": shuf.min(),
                     "shuffled_max": shuf.max(), "n_shuffles": len(shuf),
                     "p_one_sided": (1 + (shuf <= real + 1e-9).sum()) / (1 + len(shuf)),
                     "primary": rule == PRIMARY and clf == "Mean of five"})
    return pd.DataFrame(rows), tot


def bootstrap_curves(df, rule=PRIMARY, budgets=BUDGETS, n_boot=N_BOOT):
    """{classifier: (n_boot, budgets) failures caught in time order}, plus the mean model."""
    rng = np.random.default_rng(0)
    total = {c: np.zeros((n_boot, len(budgets))) for c in CLFS}
    for block, g in df[df.arm == "time"].groupby("block"):
        y = g.y.to_numpy()
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        idx = np.hstack([rng.choice(pos, (n_boot, len(pos))), rng.choice(neg, (n_boot, len(neg)))])
        k = queue_length(budgets, len(y))
        for clf in CLFS:
            order = queue_order(g[f"{clf}_{rule}"].to_numpy(), block)
            rank = np.empty(len(y), int)
            rank[order] = np.arange(len(y))
            ranked = y[order][np.sort(rank[idx], axis=1)]
            caught = np.hstack([np.zeros((n_boot, 1), int), np.cumsum(ranked, axis=1)])
            total[clf] += caught[:, k]
    total["Mean of five"] = np.mean([total[c] for c in CLFS], axis=0)
    return total


def budget_curve(table, boot):
    t = table[table.rule == PRIMARY]
    tot = t.groupby(["arm", "classifier", "budget", "repeat"])[
        ["caught", "failures", "queue", "n"]].sum().reset_index()
    mean = tot.groupby(["arm", "budget", "repeat"])[
        ["caught", "failures", "queue", "n"]].mean().reset_index()
    tot = pd.concat([tot, mean.assign(classifier="Mean of five")], ignore_index=True)
    exp = (t[(t.arm == "time") & (t.classifier == CLFS[0])]
           .assign(e=lambda d: d.queue * d.failures / d.n).groupby("budget").e.sum())
    rows = []
    for clf in [*CLFS, "Mean of five"]:
        g = tot[tot.classifier == clf]
        real = g[g.arm == "time"].set_index("budget")
        lo, hi = np.quantile(boot[clf], [0.025, 0.975], axis=0)
        rows.append(pd.DataFrame({
            "classifier": clf, "budget": real.index, "queue": real.queue.to_numpy(),
            "failures": real.failures.to_numpy(), "caught": real.caught.to_numpy(),
            "recall": (real.caught / real.failures).to_numpy(),
            "recall_lo": lo / real.failures.to_numpy(), "recall_hi": hi / real.failures.to_numpy(),
            "shuffled_recall": (g[g.arm == "shuffled"].groupby("budget").caught.mean()
                                / real.failures).to_numpy(),
            "unranked_recall": (exp / real.failures).to_numpy()}))
    return pd.concat(rows, ignore_index=True)


def cost_model(table):
    """Net value = ratio * failures caught - units inspected, against inspecting nothing.

    For every block after the first, each policy picks the budget with the highest net
    value over the earlier blocks (ties: smallest), then is scored on the block itself.
    'No model' may only choose between inspecting nothing and everything, because the
    expected value of an unranked queue is linear in its size. 'Hindsight' picks the best
    single budget on the scored blocks themselves and is an upper limit, not a policy.
    """
    t = table[(table.arm == "time") & (table.rule == PRIMARY)]
    rows = []
    for clf in [*CLFS, "No model"]:
        g = t[t.classifier == (CLFS[0] if clf == "No model" else clf)]
        if clf == "No model":
            g = g[g.budget.isin([0.0, 1.0])]
        caught = g.pivot(index="block", columns="budget", values="caught").to_numpy()
        queue = g.pivot(index="block", columns="budget", values="queue").to_numpy()
        units = g.groupby("block").n.first().to_numpy()
        opts = np.sort(g.budget.unique())
        for ratio in COST_RATIOS:
            net = ratio * caught - queue
            pick = [int(np.argmax(net[:b].sum(axis=0))) for b in range(1, len(net))]
            at = (np.arange(1, len(net)), pick)
            rows.append({"policy": clf, "cost_ratio": ratio,
                         "net_per_1000": 1000 * net[at].sum() / units[1:].sum(),
                         "inspected_share": queue[at].sum() / units[1:].sum(),
                         "caught": caught[at].sum(),
                         "hindsight_net_per_1000":
                             1000 * net[1:].sum(axis=0).max() / units[1:].sum(),
                         "hindsight_budget": opts[int(np.argmax(net[1:].sum(axis=0)))]})
    out = pd.DataFrame(rows)
    base = out[out.policy == "No model"].set_index("cost_ratio").net_per_1000
    out["gain_vs_no_model"] = out.net_per_1000 - out.cost_ratio.map(base)
    return out


# ---------------------------------------------------------------------------
def fig_matched(test, tot, n_fail):
    names = ["Mean of five", *CLFS]
    fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
    rng = np.random.default_rng(0)
    g = tot[tot.rule == PRIMARY]
    for i, name in enumerate(names):
        shuf = g[(g.classifier == name) & (g.arm == "shuffled")].caught.to_numpy()
        real = g[(g.classifier == name) & (g.arm == "time")].caught.item()
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(shuf)), 100 * shuf / n_fail, s=22,
                   color=VAL_C, alpha=0.6, lw=0,
                   label=f"Matched control ({len(shuf)} shuffles)" if i == 0 else None)
        ax.plot(i, 100 * real / n_fail, "D", color=TRAIN_C, ms=9, mec="white",
                label="Real time order" if i == 0 else None)
    ax.axvline(0.5, color=NEUTRAL, lw=0.8)
    ax.set_xticks(range(len(names)), ["Mean of\nfive (primary)"] +
                  [CLF_LONG[c].replace(" ", "\n", 1) for c in CLFS], fontsize=8, color=TEXT2)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, None)
    ax.set_ylabel("Failures caught in a 10% queue (%)")
    fig.legend(loc="outside lower center", ncols=2)
    save(fig, "secom_matched_control")


def fig_budget(curve):
    names = ["Mean of five", *CLFS]
    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True,
                             layout="constrained")
    for ax, name in zip(axes.flat, names):
        c = curve[curve.classifier == name]
        x = 100 * c.budget
        ax.fill_between(x, 100 * c.recall_lo, 100 * c.recall_hi, color=TRAIN_C, alpha=0.18,
                        lw=0, label="95% bootstrap interval")
        ax.plot(x, 100 * c.recall, color=TRAIN_C, label="Time order")
        ax.plot(x, 100 * c.shuffled_recall, color=VAL_C, label="Matched control (mean)")
        ax.plot(x, 100 * c.unranked_recall, color=TEXT2, ls="--", lw=1.2, label="Unranked queue")
        ax.set_title(CLF_LONG.get(name, name + " models"))
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 100)
    fig.supxlabel("Inspection budget (% of units)", fontsize=9, color=TEXT)
    fig.supylabel("Failures caught (%)", fontsize=9, color=TEXT)
    fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(fig, "secom_budget_curve")


def fig_cost(cost):
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    for clf in CLFS:
        c = cost[cost.policy == clf]
        ax.plot(c.cost_ratio, c.gain_vs_no_model, color=COLOR[clf], marker=MARKER[clf],
                markevery=(10, 20), label=CLF_LONG[clf])
    ax.axhline(0, color=TEXT2, ls="--", lw=1.2)
    ax.annotate("same as no model", (100, 0), xytext=(0, 4), textcoords="offset points",
                ha="right", fontsize=8, color=TEXT2)
    ax.set_xlim(1, 100)
    ax.set_xlabel("Cost of a missed failure, in inspections")
    ax.set_ylabel("Net gain over no model\n(inspections saved per 1,000 units)")
    fig.legend(loc="outside lower center", ncols=3)
    save(fig, "secom_cost_model")


def main():
    df = pd.read_csv(RESULTS / "matched_scores.csv.gz")
    n_fail = int(df[df.arm == "time"].y.sum())
    table = caught_table(df, BUDGETS)
    test, tot = matched_test(table)
    curve = budget_curve(table, bootstrap_curves(df))
    cost = cost_model(caught_table(df[df.arm == "time"], CHOICES))
    test.to_csv(RESULTS / "matched_test.csv", index=False)
    curve.to_csv(RESULTS / "budget_curve.csv", index=False)
    cost.to_csv(RESULTS / "cost_model.csv", index=False)
    fig_matched(test, tot, n_fail)
    fig_budget(curve)
    fig_cost(cost)
    print(test.round(3).to_string(index=False))
    print(curve[curve.budget.isin([0.05, 0.1, 0.2, 0.3, 0.5])].round(3).to_string(index=False))
    print(cost[cost.cost_ratio.isin([5, 10, 20, 25, 30, 50, 100])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
