"""The matched control must change only which sensor rows sit at which time."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from matched import shuffle_within_class  # noqa: E402


def test_shuffle_keeps_units_and_labels_but_moves_rows():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.1).astype(int)
    source = shuffle_within_class(y, rng)
    assert np.array_equal(np.sort(source), np.arange(500))   # same units, each used once
    assert np.array_equal(y[source], y)                      # every position keeps its label
    for label in (0, 1):                                     # both classes are really shuffled
        at = np.flatnonzero(y == label)
        assert (source[at] != at).mean() > 0.8
