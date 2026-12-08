"""The fast k-NN CV scorer must agree with sklearn's KNeighborsClassifier.

With continuous features the agreement is exact. When several training points sit at
exactly the same distance from a query (duplicate rows), both methods are correct but
may keep a different tied point at the k-th position, so a small difference is allowed.
"""
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from experiment import GRIDS, knn_cv_fold  # noqa: E402


def _max_diff(round_to):
    rng = np.random.default_rng(0)
    Xa = rng.normal(size=(400, 6))
    Xb = rng.normal(size=(150, 6))
    if round_to is not None:
        Xa, Xb = Xa.round(round_to), Xb.round(round_to)
    ya = (Xa[:, 0] + rng.normal(size=400) > 0).astype(int)
    Xb = np.vstack([Xb, Xa[:20]])
    yb = (Xb[:, 0] > 0).astype(int)
    worst = 0.0
    for p, (tr, va) in zip(GRIDS["KNN"], knn_cv_fold(Xa, ya, Xb, yb, GRIDS["KNN"])):
        m = KNeighborsClassifier(**p).fit(Xa, ya)
        worst = max(worst, abs(tr - accuracy_score(ya, m.predict(Xa))),
                    abs(va - accuracy_score(yb, m.predict(Xb))))
    return worst


def test_exact_without_distance_ties():
    assert _max_diff(None) == 0.0


def test_close_with_duplicate_points():
    assert _max_diff(1) <= 0.01


if __name__ == "__main__":
    test_exact_without_distance_ties()
    test_close_with_duplicate_points()
    print("ok")
