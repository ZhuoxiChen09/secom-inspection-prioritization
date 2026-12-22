"""The published page must be up to date and agree with results/budget_curve.csv."""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from build_page import build  # noqa: E402


def test_page_is_rebuilt_from_the_current_results():
    assert (ROOT / "docs" / "index.html").read_text(encoding="utf-8") == build()


def test_page_data_reproduces_the_budget_curve():
    html = (ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    data = json.loads(re.search(r"^const D=(.*);$", html, re.M).group(1))
    curve = pd.read_csv(ROOT / "results" / "budget_curve.csv")
    curve = curve[curve.classifier != "Mean of five"]
    assert len(curve) == 250
    for r in curve.itertuples():
        pct = round(100 * r.budget)
        queue = [pct * b["n"] // 100 for b in data["blocks"]]
        ranks = data["models"][r.classifier]["ranks"]
        assert sum(queue) == r.queue
        assert sum(sum(x < q for x in block) for block, q in zip(ranks, queue)) == r.caught
