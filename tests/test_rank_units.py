"""The command-line tool: train on past units, rank new ones, refuse bad input."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from rank_units import main  # noqa: E402


def make_units(n, start, seed):
    """Units whose failures have a high reading on sensor a."""
    rng = np.random.default_rng(seed)
    failed = (np.arange(n) % 10 == 0).astype(int)
    df = pd.DataFrame({"unit": [f"u{seed}-{i}" for i in range(n)],
                       "time": pd.date_range(start, periods=n, freq="h"), "failed": failed,
                       "a": rng.normal(size=n) + 8 * failed, "b": rng.normal(size=n)})
    df.loc[3, "b"] = np.nan
    return df


@pytest.fixture
def files(tmp_path):
    make_units(200, "2008-01-01", 1).to_csv(tmp_path / "history.csv", index=False)
    make_units(50, "2008-02-01", 2).to_csv(tmp_path / "new.csv", index=False)
    return tmp_path


def run_train(d, history="history.csv", clf="DT"):
    return main(["train", str(d / history), "--classifier", clf, "--out", str(d / "m.joblib")])


def run_rank(d, units="new.csv", out="queue.csv", *extra):
    return main(["rank", str(d / units), "--model", str(d / "m.joblib"),
                 "--out", str(d / out), *extra])


@pytest.mark.parametrize("clf", ["DT", "KNN"])
def test_queue_holds_the_budget_and_finds_the_failures(files, capsys, clf):
    assert run_train(files, clf=clf) == 0 and run_rank(files) == 0
    queue = pd.read_csv(files / "queue.csv")
    new = pd.read_csv(files / "new.csv")
    assert len(queue) == 5 and (queue.inspect == 1).all()
    assert set(queue.unit) == set(new.unit[new.failed == 1])
    assert (new.unit[queue.row - 1].to_numpy() == queue.unit).all()
    assert "holds 5 of 5 failures" in capsys.readouterr().out


def test_ranking_never_uses_the_outcome(files):
    run_train(files)
    new = pd.read_csv(files / "new.csv")
    new.assign(failed=1 - new.failed).to_csv(files / "flipped.csv", index=False)
    new.drop(columns="failed").to_csv(files / "unknown.csv", index=False)
    for name in ("new", "flipped", "unknown"):
        assert run_rank(files, f"{name}.csv", f"{name}_q.csv", "--all") == 0
    first = (files / "new_q.csv").read_text()
    assert len(first.splitlines()) == 51
    assert first == (files / "flipped_q.csv").read_text() == (files / "unknown_q.csv").read_text()


def test_history_is_sorted_by_time_before_tuning(files):
    run_train(files)
    run_rank(files, "new.csv", "a.csv", "--all")
    pd.read_csv(files / "history.csv").sample(frac=1, random_state=0).to_csv(
        files / "mixed.csv", index=False)
    run_train(files, "mixed.csv")
    run_rank(files, "new.csv", "b.csv", "--all")
    assert (files / "a.csv").read_text() == (files / "b.csv").read_text()


def test_warns_when_units_are_not_in_the_future(files, capsys):
    run_train(files)
    assert run_rank(files) == 0
    assert "warning" not in capsys.readouterr().err
    assert run_rank(files, "history.csv") == 0
    assert "older than the end of the training history" in capsys.readouterr().err


def test_bad_input_gives_a_clear_error(files, capsys):
    history = pd.read_csv(files / "history.csv")
    bad = {"no_label": history.drop(columns="failed"),
           "odd_label": history.assign(failed=2),
           "late_failures": history.assign(failed=[0] * 180 + [1] * 20),
           "text": history.assign(b="high")}
    for name, df in bad.items():
        df.to_csv(files / f"{name}.csv", index=False)
        assert run_train(files, f"{name}.csv") == 2
        assert capsys.readouterr().err.startswith("error: ")
    assert run_train(files, "absent.csv") == 2
    assert run_rank(files) == 2  # no model yet
    run_train(files)
    pd.read_csv(files / "new.csv").drop(columns="a").to_csv(files / "short.csv", index=False)
    assert run_rank(files, "short.csv") == 2
    assert run_rank(files, "new.csv", "queue.csv", "--budget", "1") == 2
    assert not (files / "queue.csv").exists()
