"""Checks for the time-ordered evaluation: no look-ahead, and a correct random baseline."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from temporal import random_queue_interval, top_caught, walk_forward  # noqa: E402


def test_training_always_precedes_test_and_blocks_tile_the_rest():
    splits = walk_forward(1567)
    for tr, te in splits:
        assert tr.max() < te.min()
        assert np.array_equal(tr, np.arange(te.min()))
    tested = np.concatenate([te for _, te in splits])
    assert np.array_equal(tested, np.arange(round(0.4 * 1567), 1567))


def test_queue_takes_the_highest_scores():
    y = np.array([0] * 18 + [1, 1])
    assert top_caught(y, np.arange(20.0), seed=0) == (2, 2)


def test_single_block_baseline_is_hypergeometric():
    block = pd.DataFrame({"n_test": [200], "failures": [15], "queue": [20]})
    mean, lo, hi = random_queue_interval(block)
    assert np.isclose(mean, 20 * 15 / 200)
    assert (lo, hi) == tuple(int(v) for v in hypergeom(200, 15, 20).interval(0.95))
