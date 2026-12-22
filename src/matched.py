"""Matched control for the time-ordered SECOM study, saving per-unit scores.

The random control in temporal.py differs from the time-ordered arm in more than time
order: its tuning folds are shuffled and its test sets hold more failures. Here the
only difference is which sensor readings sit at which point in time.

For each walk-forward block, take the block and all earlier units. The control shuffles
the sensor rows among the failures and, separately, among the passes. Labels stay in
place, so the pool of units, and the size and failure count of the training set, of
every tuning fold and of the test block, are identical to the time-ordered arm. Both
arms then run the same code with the same time-ordered tuning folds.

If sensor readings, given the label, did not depend on time, the real ordering would be
just another shuffle. Ranking it among N_SHUFFLES shuffles gives a permutation test.

The p-value is approximate: each block is shuffled on its own, so a unit can be tested in
several blocks of one shuffle, which never happens in the real order. (Note added after
the run.)

Fixed before the run:
  primary comparison  failures caught by the 10% queue, summed over blocks and averaged
                      over the five classifiers, tuned for recall10; one-sided test
                      that time order catches fewer
  secondary           the other tuning rules, single classifiers, other budgets, costs

Output: results/matched_scores.csv.gz, one row per arm x repeat x tested unit, with a
score column per classifier x tuning rule. `row` is the unit's position in time order;
in the control, `source_row` is the unit whose sensor readings were used there.
Finished jobs are cached in results/parts/, so an interrupted run resumes.

Run from the repository root:  python src/matched.py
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

import experiment  # noqa: E402
from temporal import RESULTS, load_secom_in_time_order, run_block, walk_forward  # noqa: E402

PARTS = RESULTS / "parts"
N_SHUFFLES = 19


def shuffle_within_class(y_pool, rng):
    """Positions to read sensor rows from: a permutation that preserves every label."""
    source = np.arange(len(y_pool))
    for label in (0, 1):
        at = np.flatnonzero(y_pool == label)
        source[at] = rng.permutation(at)
    return source


def run_job(arm: str, repeat: int, block: int) -> str:
    path = PARTS / f"matched_{arm}_{repeat:02d}_{block}.csv"
    if path.exists():
        return f"{path.stem} cached"
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Skipping features without any observed")
    experiment.N_JOBS = 1
    t0 = time.time()
    X, y, _, _ = load_secom_in_time_order()
    tr, te = walk_forward(len(y))[block]
    n = te[-1] + 1
    source = np.arange(n)
    if arm == "shuffled":
        source = shuffle_within_class(y[:n], np.random.default_rng([2026, repeat, block]))
    scores: dict = {}
    # Repeat 0 of the time arm uses the seeds of temporal.py, so it must reproduce it.
    run_block(X.iloc[source].reset_index(drop=True), y[:n], tr, te, True,
              100 * repeat + block, scores)
    out = pd.DataFrame({"arm": arm, "repeat": repeat, "block": block, "row": te,
                        "source_row": source[te], "y": y[te], **scores})
    tmp = path.with_suffix(".tmp")
    out.to_csv(tmp, index=False)
    tmp.replace(path)
    return f"{path.stem} done in {time.time() - t0:.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    n_blocks = len(walk_forward(1567))
    jobs = [("time", 0, b) for b in range(n_blocks)]
    jobs += [("shuffled", r, b) for r in range(1, N_SHUFFLES + 1) for b in range(n_blocks)]
    with ProcessPoolExecutor(args.workers, max_tasks_per_child=1) as pool:
        futures = [pool.submit(run_job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            print(f"[{i}/{len(jobs)}] {f.result()}", flush=True)
    parts = [pd.read_csv(PARTS / f"matched_{a}_{r:02d}_{b}.csv") for a, r, b in jobs]
    pd.concat(parts, ignore_index=True).to_csv(
        RESULTS / "matched_scores.csv.gz", index=False,
        compression={"method": "gzip", "mtime": 0})


if __name__ == "__main__":
    main()
