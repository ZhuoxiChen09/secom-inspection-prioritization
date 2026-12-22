"""Does dropping the sensors that shift most over time help rank future units?

Uses the walk-forward blocks, models and time-ordered tuning of temporal.py. For each
block, every usable sensor (at least two distinct values in the training set) gets a
shift score from the training set alone: the Kolmogorov-Smirnov distance between its
readings in the earlier and the later half of the training units, among passing units
only, so that a changing failure rate is not mistaken for a changing sensor. A sensor
with fewer than MIN_OBSERVED readings in either half cannot be checked and counts as
fully shifted.

Arms, all with the same seeds, folds and units:
  shifted  drop the half of the usable sensors with the highest shift scores
  random   drop the same number of usable sensors at random (N_RANDOM_DROPS draws)
The version with all sensors is the time arm of results/matched_scores.csv.gz.

Fixed before the run:
  primary comparison  failures caught by the 10% queue, summed over blocks and averaged
                      over the five classifiers, tuned for recall10; one-sided test that
                      dropping shifted sensors catches more than dropping random ones
  secondary           the difference from using all sensors, single classifiers and the
                      other tuning rules

Output: results/drop_scores.csv.gz (test scores) and results/sensor_shift.csv (shift
score and drop flag per block and sensor). Finished jobs are cached in results/parts/.

Run from the repository root:  python src/drop_shifted.py
"""
from __future__ import annotations

import os

# One thread per job and one job per core. Must be set before numpy is imported.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import ks_2samp  # noqa: E402

import experiment  # noqa: E402
from temporal import RESULTS, load_secom_in_time_order, run_block, walk_forward  # noqa: E402

PARTS = RESULTS / "parts"
N_RANDOM_DROPS = 19
DROP_SHARE = 0.5
MIN_OBSERVED = 20


def usable_sensors(X_tr):
    return [c for c in X_tr.columns if X_tr[c].nunique(dropna=True) > 1]


def shift_scores(X_tr, y_tr):
    """KS distance between the earlier and later half of the training units, passes only."""
    half = len(X_tr) // 2
    early, late = X_tr[:half][y_tr[:half] == 0], X_tr[half:][y_tr[half:] == 0]
    out = {}
    for c in usable_sensors(X_tr):
        a, b = early[c].dropna(), late[c].dropna()
        out[c] = (ks_2samp(a, b).statistic if min(len(a), len(b)) >= MIN_OBSERVED else 1.0)
    return pd.Series(out)


def sensors_to_drop(shift: pd.Series, arm: str, repeat: int, block: int):
    k = int(DROP_SHARE * len(shift))
    if arm == "shifted":
        return list(shift.sort_values(ascending=False, kind="stable").index[:k])
    rng = np.random.default_rng([2026, 4, repeat, block])
    return list(rng.choice(shift.index.to_numpy(), k, replace=False))


def run_job(arm: str, repeat: int, block: int) -> str:
    path = PARTS / f"drop_{arm}_{repeat:02d}_{block}.csv"
    if path.exists():
        return f"{path.stem} cached"
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Skipping features without any observed")
    experiment.N_JOBS = 1
    t0 = time.time()
    X, y, _, _ = load_secom_in_time_order()
    tr, te = walk_forward(len(y))[block]
    drop = sensors_to_drop(shift_scores(X.iloc[tr], y[tr]), arm, repeat, block)
    scores: dict = {}
    run_block(X.drop(columns=drop), y, tr, te, True, block, scores)
    out = pd.DataFrame({"arm": arm, "repeat": repeat, "block": block, "row": te,
                        "y": y[te], **scores})
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)
    return f"{path.stem} done in {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    X, y, _, _ = load_secom_in_time_order()
    splits = walk_forward(len(y))
    rows = []
    for block, (tr, _) in enumerate(splits):
        shift = shift_scores(X.iloc[tr], y[tr])
        dropped = set(sensors_to_drop(shift, "shifted", 0, block))
        rows.append(pd.DataFrame({"block": block, "sensor": shift.index, "shift": shift.values,
                                  "dropped": [c in dropped for c in shift.index]}))
    pd.concat(rows).to_csv(RESULTS / "sensor_shift.csv", index=False)

    jobs = [("shifted", 0, b) for b in range(len(splits))]
    jobs += [("random", r, b) for r in range(1, N_RANDOM_DROPS + 1) for b in range(len(splits))]
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(jobs)}] {f.result()}", flush=True)
    parts = [pd.read_csv(PARTS / f"drop_{a}_{r:02d}_{b}.csv") for a, r, b in jobs]
    pd.concat(parts, ignore_index=True).to_csv(
        RESULTS / "drop_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
