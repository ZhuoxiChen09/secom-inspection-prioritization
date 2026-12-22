"""Build docs/index.html, the interactive budget explorer, from saved results.

The page holds each failure's position in every model's ranking and does its own sums,
so nothing is typed in by hand. tests/test_page.py checks its numbers against results/.

Run from the repository root:  python src/build_page.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis import CLF_LONG, CLFS, RESULTS, queue_order
from budget import PRIMARY

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).with_name("page_template.html")
KEEP_INPUTS = Path(__file__).with_name("page_keep_inputs.html")


def date_range(start, end):
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    left = f"{a:%b} {a.day}"
    return f"{left}–{b.day}" if a.month == b.month else f"{left}–{b:%b} {b.day}"


def page_data():
    scores = pd.read_csv(RESULTS / "matched_scores.csv.gz")
    real = scores[scores.arm == "time"]
    blocks = pd.read_csv(RESULTS / "temporal_blocks.csv")
    dates = blocks[blocks.arm == "time"].drop_duplicates("block").set_index("block")
    curve = pd.read_csv(RESULTS / "budget_curve.csv")
    models = {}
    for clf in CLFS:
        ranks = []
        for block, g in real.groupby("block"):
            order = queue_order(g[f"{clf}_{PRIMARY}"].to_numpy(), block)
            ranks.append([int(i) for i in np.flatnonzero(g.y.to_numpy()[order] == 1)])
        c = curve[curve.classifier == clf].sort_values("budget")
        models[clf] = {"name": CLF_LONG[clf][0].upper() + CLF_LONG[clf][1:], "ranks": ranks,
                       "control": c.shuffled_recall.round(5).tolist(),
                       "lo": c.recall_lo.round(5).tolist(), "hi": c.recall_hi.round(5).tolist()}
    return {"shuffles": int(scores[scores.arm == "shuffled"]["repeat"].nunique()),
            "blocks": [{"label": date_range(dates.test_start[b], dates.test_end[b]),
                        "n": len(g), "f": int(g.y.sum())} for b, g in real.groupby("block")],
            "models": models}


def build():
    data = page_data()
    units, failures = (sum(b[k] for b in data["blocks"]) for k in ("n", "f"))
    cost = pd.read_csv(RESULTS / "cost_model.csv")
    pays = cost[(cost.classifier == "RF") & (cost.gain_per_1000 > 0)].cost_ratio
    html = TEMPLATE.read_text(encoding="utf-8")
    for key, value in {"/*DATA*/null": json.dumps(data, separators=(",", ":"), ensure_ascii=False),
                       "/*HOT*/": KEEP_INPUTS.read_text(encoding="utf-8").strip(),
                       "__UNITS__": str(units), "__FAILURES__": str(failures),
                       "__ONE__": f"{100 / failures:.1f}",
                       "__RF_LO__": str(pays.min()), "__RF_HI__": str(pays.max())}.items():
        assert key in html, key
        html = html.replace(key, value)
    return html


if __name__ == "__main__":
    out = ROOT / "docs" / "index.html"
    out.parent.mkdir(exist_ok=True)
    out.write_text(build(), encoding="utf-8")
    print(f"wrote {out} ({out.stat().st_size / 1024:.0f} KB)")
