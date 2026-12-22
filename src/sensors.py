"""Which sensors matter, and does that last? Descriptive study plus the drop test.

Reads the saved scores of matched.py and drop_shifted.py. Definitions fixed before
looking at any result:

  drop test     results/drop_test.csv. Primary comparison in drop_shifted.py.
  persistence   For each sensor, the AUC of its readings for failure, minus 0.5, in the
                starting history (first 40%) and in the later units. The statistic is the
                Spearman correlation between the two periods across sensors. If failures
                look the same over time it is as high as when sensor rows are shuffled
                within each class across all units (N_PERM shuffles, one-sided test that
                the real order is lower).
  reliance      For each block and classifier (settings tuned for recall10), shuffle one
                sensor among the test units and record 1 - Spearman correlation between
                the old and new scores, averaged over N_SHUFFLE draws. No labels are used.
                It says what a model listens to, not what causes failures.
  shift         KS distance of each sensor between a block and its training units, passes
                only, counted as shifted at a 1% Benjamini-Hochberg false discovery rate.

Run from the repository root:  python src/sensors.py
"""
from __future__ import annotations

import os

# One thread per process. Must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import false_discovery_control, ks_2samp, rankdata  # noqa: E402

import experiment  # noqa: E402
from analysis import BUDGET, CLF_LONG, CLFS, NEUTRAL, RESULTS, TEXT2, TRAIN_C, VAL_C, save  # noqa: E402
from budget import PRIMARY, caught_table  # noqa: E402
from drop_shifted import MIN_OBSERVED, usable_sensors  # noqa: E402
from experiment import build, positive_score, preprocessor  # noqa: E402
from matched import shuffle_within_class  # noqa: E402
from temporal import load_secom_in_time_order, walk_forward  # noqa: E402

N_PERM = 999
N_SHUFFLE = 3
TOP = 20


def drop_test():
    drop = pd.read_csv(RESULTS / "drop_scores.csv.gz")
    full = pd.read_csv(RESULTS / "matched_scores.csv.gz")
    full = full[full.arm == "time"].drop(columns="source_row")
    table = pd.concat([caught_table(full, np.array([BUDGET])).assign(arm="all"),
                       # tie-breaking seeds are 100 * repeat + block; the arms are separate
                       caught_table(drop, np.array([BUDGET]))], ignore_index=True)
    tot = table.groupby(["rule", "classifier", "arm", "repeat"]).caught.sum().reset_index()
    mean = tot.groupby(["rule", "arm", "repeat"]).caught.mean().reset_index()
    tot = pd.concat([mean.assign(classifier="Mean of five"), tot], ignore_index=True)
    rows = []
    for (rule, clf), g in tot.groupby(["rule", "classifier"], sort=False):
        shifted, rand = g[g.arm == "shifted"].caught.item(), g[g.arm == "random"].caught
        rows.append({"rule": rule, "classifier": clf, "all_sensors": g[g.arm == "all"].caught.item(),
                     "drop_shifted": shifted, "drop_random_mean": rand.mean(),
                     "drop_random_min": rand.min(), "drop_random_max": rand.max(),
                     "p_one_sided": (1 + (rand >= shifted - 1e-9).sum()) / (1 + len(rand)),
                     "primary": rule == PRIMARY and clf == "Mean of five"})
    return pd.DataFrame(rows), tot


def sensor_effects(R, y):
    """AUC - 0.5 per column from a matrix whose missing values are NaN."""
    ranks = rankdata(R, axis=0, nan_policy="omit")
    seen = ~np.isnan(R)
    n1, n0 = seen[y == 1].sum(axis=0), seen[y == 0].sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        auc = (np.nansum(ranks[y == 1], axis=0) - n1 * (n1 + 1) / 2) / (n1 * n0)
    return auc - 0.5


def spearman(a, b):
    ok = ~(np.isnan(a) | np.isnan(b))
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def persistence(X, y, cut, n_perm=N_PERM):
    values = X.to_numpy(float)

    def stat(v):
        early, late = sensor_effects(v[:cut], y[:cut]), sensor_effects(v[cut:], y[cut:])
        return early, late, spearman(early, late)

    early, late, real = stat(values)
    rng = np.random.default_rng(2026)
    null = np.array([stat(values[shuffle_within_class(y, rng)])[2] for _ in range(n_perm)])
    p = (1 + (null <= real).sum()) / (1 + n_perm)
    return pd.DataFrame({"sensor": X.columns, "early": early, "late": late}), real, null, p


def dropped_strength(X, y, splits, shift):
    """Mean |AUC - 0.5| in the training data of dropped and kept sensors (added afterwards,
    to explain the drop test)."""
    rows = []
    for block, (tr, _) in enumerate(splits):
        s = shift[shift.block == block].set_index("sensor").dropped
        eff = pd.Series(np.abs(sensor_effects(X.iloc[tr].to_numpy(float), y[tr])), X.columns)
        rows.append({"block": block, "dropped": eff[s.index[s]].mean(),
                     "kept": eff[s.index[~s]].mean()})
    return pd.DataFrame(rows)


def block_reliance(block):
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Skipping features without any observed")
    experiment.N_JOBS = 1
    X, y, _, _ = load_secom_in_time_order()
    tr, te = walk_forward(len(y))[block]
    chosen = pd.read_csv(RESULTS / "temporal_blocks.csv")
    chosen = chosen[(chosen.arm == "time") & (chosen.rule == PRIMARY) &
                    (chosen.block == block)].set_index("classifier").params
    pre = preprocessor([], list(X.columns)).fit(X.iloc[tr])
    names = [n.split("__")[-1] for n in pre.get_feature_names_out()]
    Ztr, Zte = pre.transform(X.iloc[tr]), pre.transform(X.iloc[te])
    rng = np.random.default_rng(block)
    perms = [rng.permutation(len(te)) for _ in range(N_SHUFFLE)]
    rows = []
    for clf in CLFS:
        model = build(clf, json.loads(chosen[clf]), block, Ztr.shape[1]).fit(Ztr, y[tr])
        base = rankdata(positive_score(model, Zte))
        for j, name in enumerate(names):
            vals = []
            for perm in perms:
                Z = Zte.copy()
                Z[:, j] = Zte[perm, j]
                s = rankdata(positive_score(model, Z))
                constant = base.std() == 0 or s.std() == 0
                vals.append(0.0 if constant else 1 - np.corrcoef(base, s)[0, 1])
            rows.append((block, clf, name, np.mean(vals)))
    return pd.DataFrame(rows, columns=["block", "classifier", "sensor", "reliance"])


def reliance(n_blocks, workers=4):
    with ProcessPoolExecutor(workers) as pool:
        return pd.concat(pool.map(block_reliance, range(n_blocks)), ignore_index=True)


def reliance_summary(rel, shift):
    """How far each model's top sensors carry over from one block to the next.

    A sensor with zero reliance is never a top sensor, so a tree that uses three sensors
    has three. `kept` is the share of a block's top sensors still in the next block's top.
    `dropped_share` is the share of top sensors that the drop test removed; it would be
    about DROP_SHARE if shifted sensors were no more useful than others.
    """
    dropped = shift.set_index(["block", "sensor"]).dropped
    top = {}
    for (clf, block), g in rel[rel.reliance > 1e-9].groupby(["classifier", "block"]):
        top[clf, block] = list(g.nlargest(TOP, "reliance").sensor)
    rows = []
    for clf in CLFS:
        sets = [set(top.get((clf, b), [])) for b in sorted(rel.block.unique())]
        pairs = [(len(a & b), len(a)) for a, b in zip(sets[:-1], sets[1:])]
        flags = [bool(dropped.get((b, s), False)) for b, ss in enumerate(sets) for s in ss]
        rows.append({"classifier": clf, "mean_top_size": np.mean([len(s) for s in sets]),
                     "kept": sum(a for a, _ in pairs) / max(1, sum(n for _, n in pairs)),
                     "in_all_blocks": " ".join(sorted(set.intersection(*sets))),
                     "dropped_share": np.mean(flags)})
    counts = pd.Series([s for ss in top.values() for s in ss]).value_counts()
    common = counts.rename_axis("sensor").reset_index(name="times_in_top")
    common = common.sort_values(["times_in_top", "sensor"], ascending=[False, True])
    return pd.DataFrame(rows), common


def shift_to_block(X, y, splits):
    rows = []
    for block, (tr, te) in enumerate(splits):
        a, b = X.iloc[tr][y[tr] == 0], X.iloc[te][y[te] == 0]
        res = []
        for c in usable_sensors(X.iloc[tr]):
            u, v = a[c].dropna(), b[c].dropna()
            if min(len(u), len(v)) >= MIN_OBSERVED:
                k = ks_2samp(u, v)
                res.append((block, c, k.statistic, k.pvalue))
        d = pd.DataFrame(res, columns=["block", "sensor", "ks", "p"])
        d["shifted"] = false_discovery_control(d.p) <= 0.01
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------------------
def fig_drop(tot):
    names = ["Mean of five", *CLFS]
    n_fail = 39
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    rng = np.random.default_rng(0)
    g = tot[tot.rule == PRIMARY]
    for i, name in enumerate(names):
        c = g[g.classifier == name]
        r = 100 * c[c.arm == "random"].caught.to_numpy() / n_fail
        first = i == 0
        ax.scatter(i + rng.uniform(-0.16, 0.16, len(r)), r, s=22, color=VAL_C, alpha=0.6, lw=0,
                   label="Drop a random half (19 draws)" if first else None)
        ax.plot(i, 100 * c[c.arm == "shifted"].caught.item() / n_fail, "D", color=TRAIN_C, ms=9,
                mec="white", label="Drop the most shifted half" if first else None)
        ax.plot([i - 0.3, i + 0.3], [100 * c[c.arm == "all"].caught.item() / n_fail] * 2,
                color=TEXT2, lw=1.5, label="All sensors" if first else None)
    ax.axvline(0.5, color=NEUTRAL, lw=0.8)
    ax.set_xticks(range(len(names)), ["Mean of\nfive (primary)"] +
                  [CLF_LONG[c].replace(" ", "\n", 1) for c in CLFS], fontsize=8, color=TEXT2)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, None)
    ax.set_ylabel("Failures caught in a 10% queue (%)")
    fig.legend(loc="outside lower center", ncols=3)
    save(fig, "secom_drop_shifted")


def fig_persistence(eff, real, null):
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
    a.axhline(0, color=NEUTRAL, lw=0.8)
    a.axvline(0, color=NEUTRAL, lw=0.8)
    a.scatter(eff.early, eff.late, s=12, color=TRAIN_C, alpha=0.5, lw=0)
    a.set_xlabel("Link to failure, first 40% of units\n(AUC minus 0.5)")
    a.set_ylabel("Link to failure, later units\n(AUC minus 0.5)")
    a.set_title("Each point is a sensor")
    b.hist(null, bins=40, color=VAL_C, alpha=0.7, label=f"{len(null)} within-class shuffles")
    b.axvline(real, color=TRAIN_C, label="Real time order")
    b.set_xlabel("Correlation between the two periods")
    b.set_ylabel("Shuffles")
    b.set_title("Do the same sensors keep mattering?")
    fig.legend(*b.get_legend_handles_labels(), loc="outside lower right", ncols=2)
    save(fig, "secom_sensor_persistence")


def main():
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Skipping features without any observed")
    X, y, _, _ = load_secom_in_time_order()
    splits = walk_forward(len(y))
    test, tot = drop_test()
    test.to_csv(RESULTS / "drop_test.csv", index=False)
    fig_drop(tot)
    print(test.round(3).to_string(index=False))

    eff, real, null, p = persistence(X, y, len(splits[0][0]))
    eff.dropna().to_csv(RESULTS / "sensor_effects.csv", index=False)
    pd.DataFrame([{"real": real, "null_mean": null.mean(), "null_lo": np.quantile(null, 0.025),
                   "null_hi": np.quantile(null, 0.975), "p_one_sided": p,
                   "n_shuffles": len(null)}]).to_csv(
        RESULTS / "sensor_persistence.csv", index=False)
    fig_persistence(eff.dropna(), real, null)
    print(f"persistence real {real:.3f}, shuffles {null.mean():.3f} "
          f"[{np.quantile(null, .025):.3f}, {np.quantile(null, .975):.3f}], p {p:.3f}")

    shift = shift_to_block(X, y, splits)
    shift.to_csv(RESULTS / "sensor_block_shift.csv", index=False)
    print(shift.groupby("block").shifted.agg(["sum", "size", "mean"]).round(2))

    history_shift = pd.read_csv(RESULTS / "sensor_shift.csv")
    strength = dropped_strength(X, y, splits, history_shift)
    strength.to_csv(RESULTS / "sensor_drop_strength.csv", index=False)
    print(strength.round(4).to_string(index=False))

    rel = reliance(len(splits))
    rel.round(6).to_csv(RESULTS / "sensor_reliance.csv", index=False)
    overlap, common = reliance_summary(rel, history_shift)
    overlap.to_csv(RESULTS / "sensor_overlap.csv", index=False)
    common.to_csv(RESULTS / "sensor_top_counts.csv", index=False)
    print(overlap.round(2).to_string(index=False))
    print(common.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
