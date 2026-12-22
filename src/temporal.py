"""SECOM inspection study in time order, with models tuned for the inspection queue.

Walk-forward evaluation: units are sorted by test timestamp. The first 40% are the
initial history; the remaining 60% are cut into six consecutive blocks. For each
block, models are tuned and fit on every earlier unit, then rank the units in the
block, and the top 10% of the block form the review queue.

Two arms:
  time    the walk-forward evaluation above, with time-ordered inner folds
  random  a control with the same train and test sizes, drawn at random
          (stratified, N_RANDOM repeats per block), with stratified inner folds

Three ways to choose hyperparameters, from the same inner folds:
  accuracy  mean validation accuracy (as in the class report)
  ap        mean validation average precision
  recall10  mean share of validation failures in the top 10% of the fold

Outputs: results/temporal_blocks.csv (one row per arm x repeat x block x classifier
x tuning rule) and results/temporal_summary.csv.

Run from the repository root:  python src/temporal.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split

from analysis import BUDGET, queue_order
from data import RAW, load_secom
from experiment import CLASSIFIERS, build, grid_for, positive_score, preprocessor

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

INITIAL_FRAC = 0.4
N_BLOCKS = 6
INNER_FOLDS = 4
N_RANDOM = 5
RULES = ["accuracy", "ap", "recall10"]


def load_secom_in_time_order():
    X, y, meta = load_secom()
    labels = pd.read_csv(RAW / "secom" / "secom_labels.data", sep=r"\s+", header=None,
                         names=["label", "timestamp"])
    t = pd.to_datetime(labels.timestamp, format="%d/%m/%Y %H:%M:%S")
    order = np.argsort(t.to_numpy(), kind="stable")
    return (X.iloc[order].reset_index(drop=True), y[order],
            t.iloc[order].reset_index(drop=True), meta)


def walk_forward(n: int, initial_frac: float = INITIAL_FRAC, n_blocks: int = N_BLOCKS):
    """(train_idx, test_idx) pairs over time-ordered rows; training always precedes test."""
    edges = np.linspace(int(round(initial_frac * n)), n, n_blocks + 1).round().astype(int)
    return [(np.arange(a), np.arange(a, b)) for a, b in zip(edges[:-1], edges[1:])]


def top_caught(y, scores, seed: int) -> tuple[int, int]:
    """(failures caught, queue length) for a queue of BUDGET of the units."""
    k = int(np.floor(BUDGET * len(y)))
    return int(y[queue_order(scores, seed)[:k]].sum()), k


def tune(name, grid, folds, seed):
    """Index of the chosen setting under each rule. Ties go to the simplest setting."""
    table = np.zeros((len(grid), len(folds), len(RULES)))
    for f, (Za, ya, Zb, yb) in enumerate(folds):
        for c, params in enumerate(grid):
            model = build(name, params, seed, Za.shape[1]).fit(Za, ya)
            s = positive_score(model, Zb)
            caught, _ = top_caught(yb, s, seed + f)
            table[c, f] = (accuracy_score(yb, model.predict(Zb)),
                           average_precision_score(yb, s), caught / yb.sum())
    mean = table.mean(axis=1)
    return {r: int(np.flatnonzero(mean[:, i] >= mean[:, i].max() - 1e-12)[0])
            for i, r in enumerate(RULES)}


def run_block(X, y, tr, te, time_ordered: bool, seed: int, scores: dict | None = None):
    """One row per classifier x tuning rule. If `scores` is given, it also receives the
    test scores under the key "classifier_rule"."""
    X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y[tr], y[te]
    numeric = list(X.columns)
    splitter = (TimeSeriesSplit(n_splits=INNER_FOLDS) if time_ordered else
                StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=seed))
    folds = []
    for a, b in splitter.split(X_tr, y_tr):
        assert 0 < y_tr[a].sum() and 0 < y_tr[b].sum(), "inner fold without failures"
        pre = preprocessor([], numeric).fit(X_tr.iloc[a])
        folds.append((pre.transform(X_tr.iloc[a]), y_tr[a], pre.transform(X_tr.iloc[b]), y_tr[b]))

    pre = preprocessor([], numeric).fit(X_tr)
    Ztr, Zte = pre.transform(X_tr), pre.transform(X_te)
    rows = []
    for name in CLASSIFIERS:
        grid = grid_for(name, Ztr.shape[1])
        chosen = tune(name, grid, folds, seed)
        fitted = {}
        for rule, c in chosen.items():
            if c not in fitted:
                model = build(name, grid[c], seed, Ztr.shape[1]).fit(Ztr, y_tr)
                fitted[c] = positive_score(model, Zte)
            s = fitted[c]
            if scores is not None:
                scores[f"{name}_{rule}"] = s
            caught, k = top_caught(y_te, s, seed)
            rows.append({"classifier": name, "rule": rule, "params": json.dumps(grid[c]),
                         "n_train": len(tr), "n_test": len(te), "failures": int(y_te.sum()),
                         "queue": k, "caught": caught,
                         "auc": roc_auc_score(y_te, s),
                         "ap": average_precision_score(y_te, s)})
    return rows


def random_queue_interval(blocks: pd.DataFrame, level: float = 0.95):
    """Expected catch and central interval for random queues, summed over blocks."""
    from scipy.stats import hypergeom

    pmf = np.array([1.0])
    for b in blocks.itertuples():
        pmf = np.convolve(pmf, hypergeom(b.n_test, b.failures, b.queue).pmf(
            np.arange(b.queue + 1)))
    cdf = np.cumsum(pmf)
    tail = (1 - level) / 2
    return (float(np.arange(len(pmf)) @ pmf),
            int(np.searchsorted(cdf, tail)), int(np.searchsorted(cdf, 1 - tail)))


def summarize(res: pd.DataFrame) -> pd.DataFrame:
    keys = ["arm", "rule", "classifier"]
    per_rep = res.groupby(keys + ["repeat"]).agg(
        caught=("caught", "sum"), failures=("failures", "sum"), queue=("queue", "sum"),
        auc=("auc", "mean")).reset_index()
    per_rep["recall"] = per_rep.caught / per_rep.failures
    out = per_rep.groupby(keys).agg(
        caught=("caught", "mean"), failures=("failures", "mean"), queue=("queue", "mean"),
        recall=("recall", "mean"), recall_min=("recall", "min"),
        recall_max=("recall", "max"), auc=("auc", "mean")).reset_index()
    rand = {}
    for (arm, rep), g in res[(res.classifier == CLASSIFIERS[0]) &
                             (res.rule == RULES[0])].groupby(["arm", "repeat"]):
        rand.setdefault(arm, []).append(random_queue_interval(g))
    for i, col in enumerate(["random_caught", "random_lo", "random_hi"]):
        out[col] = out.arm.map({a: np.mean([v[i] for v in vals]) for a, vals in rand.items()})
    return out


def main():
    X, y, t, meta = load_secom_in_time_order()
    splits = walk_forward(len(y))
    rows = []
    for block, (tr, te) in enumerate(splits):
        jobs = [("time", 0, tr, te)]
        for rep in range(N_RANDOM):
            pool_tr, pool_te = train_test_split(
                np.arange(len(y)), train_size=len(tr), test_size=len(te), stratify=y,
                random_state=100 * rep + block)
            jobs.append(("random", rep, pool_tr, pool_te))
        for arm, rep, a, b in jobs:
            seed = 100 * rep + block
            meta_row = {"arm": arm, "repeat": rep, "block": block}
            if arm == "time":
                meta_row.update(test_start=str(t.iloc[b[0]]), test_end=str(t.iloc[b[-1]]))
            rows += [{**meta_row, **r} for r in run_block(X, y, a, b, arm == "time", seed)]
            print(f"block {block} {arm} rep {rep} done", flush=True)
        pd.DataFrame(rows).to_csv(RESULTS / "temporal_blocks.csv", index=False)
    res = pd.DataFrame(rows)
    summary = summarize(res)
    summary.to_csv(RESULTS / "temporal_summary.csv", index=False)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
