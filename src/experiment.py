"""Core experiment: 5 classifiers x 3 datasets x 3 partitions x 3 trials.

For every (dataset, partition, trial):
  1. Stratified outer split into training / test with the given training fraction.
  2. 5-fold stratified CV inside the training split. The same folds are used for
     every classifier, and preprocessing is fit on each training fold only.
     Training and validation accuracy are saved for every candidate setting.
  3. The setting with the highest mean validation accuracy is chosen. Exact ties
     go to the simplest setting (the first one in each grid, which is ordered
     from simplest to most complex).
  4. The chosen setting is refit on the whole training split and scored on the
     training split and on the held-out test split (accuracy and ROC AUC).

Outputs (results/):
  cv_scores.csv          one row per candidate x fold
  runs.csv               one row per outer run (chosen setting, train/val/test)
  secom_test_scores.csv  per-unit test scores on SECOM, for the inspection study
Partial results are cached in results/parts/ so an interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data import LOADERS

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PARTS = RESULTS / "parts"

PARTITIONS = [0.2, 0.5, 0.8]   # training fraction: 20/80, 50/50, 80/20
TRIALS = [0, 1, 2]
N_FOLDS = 5
N_JOBS = 4

# ---------------------------------------------------------------------------
# Hyperparameter grids, each ordered from simplest to most complex.
# ---------------------------------------------------------------------------
GRIDS = {
    "LR": [{"C": c} for c in [1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000]],
    "KNN": [{"n_neighbors": k, "weights": w}
            for k in [101, 63, 41, 25, 15, 9, 5, 3, 1]
            for w in ["uniform", "distance"]],
    "DT": [{"max_depth": d, "min_samples_leaf": leaf}
           for d in [1, 2, 4, 6, 8, 12, 16, None]
           for leaf in [20, 5, 1]],
    "RF": [{"max_features": m, "min_samples_leaf": leaf}
           for leaf in [5, 1]
           for m in [1, 2, 4, 8, 16, 32]],
    "BST": [{"max_leaf_nodes": n, "learning_rate": lr}
            for n in [2, 8, 32]
            for lr in [0.03, 0.1, 0.3]],
}
CLASSIFIERS = list(GRIDS)


def build(name: str, params: dict, seed: int, n_features: int):
    if name == "LR":
        return LogisticRegression(C=params["C"], max_iter=5000)
    if name == "KNN":
        return KNeighborsClassifier(n_jobs=N_JOBS, **params)
    if name == "DT":
        return DecisionTreeClassifier(random_state=seed, **params)
    if name == "RF":
        p = dict(params, max_features=min(params["max_features"], n_features))
        return RandomForestClassifier(n_estimators=200, n_jobs=N_JOBS, random_state=seed, **p)
    if name == "BST":
        return HistGradientBoostingClassifier(max_iter=200, early_stopping=False,
                                              random_state=seed, **params)
    raise ValueError(name)


def grid_for(name: str, n_features: int):
    """Drop RF settings that would duplicate one another once capped at n_features."""
    if name != "RF":
        return GRIDS[name]
    seen, out = set(), []
    for p in GRIDS[name]:
        key = (min(p["max_features"], n_features), p["min_samples_leaf"])
        if key not in seen:
            seen.add(key)
            out.append(p)
    return out


def preprocessor(categorical: list[str], numeric: list[str]):
    num = Pipeline([("impute", SimpleImputer(strategy="median")),
                    ("drop_constant", VarianceThreshold(0.0)),
                    ("scale", StandardScaler())])
    parts = [("num", num, numeric)]
    if categorical:
        parts.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                      categorical))
    return ColumnTransformer(parts)


# ---------------------------------------------------------------------------
# k-NN: one neighbor search per fold, every (k, weights) scored from it.
# Matches sklearn's KNeighborsClassifier (checked in tests/test_knn.py).
# ---------------------------------------------------------------------------
def knn_scores(dist, idx, y_ref, k, weights):
    labels = y_ref[idx[:, :k]].astype(float)
    if weights == "uniform":
        return labels.mean(axis=1)
    d = dist[:, :k]
    with np.errstate(divide="ignore"):
        w = 1.0 / d
    zero = (d == 0)
    has_zero = zero.any(axis=1)
    w[has_zero] = zero[has_zero].astype(float)
    return (w * labels).sum(axis=1) / w.sum(axis=1)


def knn_cv_fold(Xa, ya, Xb, yb, grid):
    kmax = min(max(p["n_neighbors"] for p in grid), len(ya))
    nn = NearestNeighbors(n_neighbors=kmax, n_jobs=N_JOBS).fit(Xa)
    dist_b, idx_b = nn.kneighbors(Xb)
    dist_a, idx_a = nn.kneighbors(Xa)      # training points include themselves, as in predict()
    out = []
    for p in grid:
        k = min(p["n_neighbors"], len(ya))
        pa = knn_scores(dist_a, idx_a, ya, k, p["weights"])
        pb = knn_scores(dist_b, idx_b, ya, k, p["weights"])
        # sklearn breaks an exact 50/50 vote toward the first class (0).
        out.append((accuracy_score(ya, pa > 0.5), accuracy_score(yb, pb > 0.5)))
    return out


def positive_score(model, X):
    return model.predict_proba(X)[:, 1]


# ---------------------------------------------------------------------------
def run_one(dataset: str, train_frac: float, trial: int, X, y, meta):
    seed = 1000 * trial + int(round(100 * train_frac))
    idx_all = np.arange(len(y))
    tr_idx, te_idx = train_test_split(idx_all, train_size=train_frac, stratify=y,
                                      random_state=seed)
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    categorical = meta["categorical"]
    numeric = [c for c in X.columns if c not in categorical]

    # ---- inner CV: shared folds, preprocessing fit per fold -------------
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
    cv_rows = []
    for fold, (a, b) in enumerate(skf.split(X_tr, y_tr)):
        pre = preprocessor(categorical, numeric).fit(X_tr.iloc[a])
        Xa, Xb = pre.transform(X_tr.iloc[a]), pre.transform(X_tr.iloc[b])
        ya, yb = y_tr[a], y_tr[b]
        nf = Xa.shape[1]
        for name in CLASSIFIERS:
            grid = grid_for(name, nf)
            if name == "KNN":
                scores = knn_cv_fold(Xa, ya, Xb, yb, grid)
            else:
                scores = []
                for p in grid:
                    m = build(name, p, seed, nf).fit(Xa, ya)
                    scores.append((accuracy_score(ya, m.predict(Xa)),
                                   accuracy_score(yb, m.predict(Xb))))
            for cid, (p, (tra, vaa)) in enumerate(zip(grid, scores)):
                cv_rows.append({"dataset": dataset, "train_frac": train_frac, "trial": trial,
                                "classifier": name, "candidate": cid,
                                "params": json.dumps(p), "fold": fold,
                                "train_acc": tra, "val_acc": vaa})
    cv = pd.DataFrame(cv_rows)

    # ---- choose, refit, test --------------------------------------------
    pre = preprocessor(categorical, numeric).fit(X_tr)
    Ztr, Zte = pre.transform(X_tr), pre.transform(X_te)
    nf = Ztr.shape[1]
    majority = int(np.mean(y_tr) >= 0.5)
    run_rows, test_scores = [], {}
    for name in CLASSIFIERS:
        summary = (cv[cv.classifier == name]
                   .groupby("candidate")
                   .agg(params=("params", "first"), train_acc=("train_acc", "mean"),
                        val_acc=("val_acc", "mean"), val_std=("val_acc", "std"))
                   .sort_index())
        best_val = summary.val_acc.max()
        n_tied = int((summary.val_acc >= best_val - 1e-12).sum())
        chosen = summary[summary.val_acc >= best_val - 1e-12].index[0]   # simplest on ties
        params = json.loads(summary.loc[chosen, "params"])
        t0 = time.time()
        model = build(name, params, seed, nf).fit(Ztr, y_tr)
        fit_s = time.time() - t0
        s_te = positive_score(model, Zte)
        test_scores[name] = s_te
        run_rows.append({
            "dataset": dataset, "train_frac": train_frac, "trial": trial, "classifier": name,
            "params": json.dumps(params), "n_tied_best": n_tied,
            "cv_train_acc": summary.loc[chosen, "train_acc"],
            "val_acc": best_val, "val_std": summary.loc[chosen, "val_std"],
            "train_acc": accuracy_score(y_tr, model.predict(Ztr)),
            "test_acc": accuracy_score(y_te, model.predict(Zte)),
            "test_auc": roc_auc_score(y_te, s_te),
            "majority_test_acc": accuracy_score(y_te, np.full_like(y_te, majority)),
            "n_train": len(y_tr), "n_test": len(y_te), "n_features": nf,
            "fit_seconds": fit_s,
        })
    runs = pd.DataFrame(run_rows)

    scores = None
    if dataset == "SECOM":
        scores = pd.DataFrame({"train_frac": train_frac, "trial": trial,
                               "row": te_idx, "y": y_te, **test_scores})
    return cv, runs, scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(LOADERS))
    args = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    for dataset in args.datasets:
        X, y, meta = LOADERS[dataset]()
        for frac in PARTITIONS:
            for trial in TRIALS:
                tag = f"{dataset}_{int(frac * 100)}_{trial}"
                if (PARTS / f"{tag}_runs.csv").exists():
                    print(f"skip {tag} (cached)", flush=True)
                    continue
                t0 = time.time()
                cv, runs, scores = run_one(dataset, frac, trial, X, y, meta)
                cv.to_csv(PARTS / f"{tag}_cv.csv", index=False)
                if scores is not None:
                    scores.to_csv(PARTS / f"{tag}_scores.csv", index=False)
                runs.to_csv(PARTS / f"{tag}_runs.csv", index=False)
                acc = ", ".join(f"{r.classifier} {r.test_acc:.3f}" for r in runs.itertuples())
                print(f"{tag}: {time.time() - t0:6.1f}s  test acc: {acc}", flush=True)
    combine()


def combine():
    for kind, out in (("cv", "cv_scores.csv"), ("runs", "runs.csv"),
                      ("scores", "secom_test_scores.csv")):
        files = sorted(PARTS.glob(f"*_{kind}.csv"))
        if files:
            pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv(
                RESULTS / out, index=False)


if __name__ == "__main__":
    main()
