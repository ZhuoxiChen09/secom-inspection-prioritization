"""Figure for the time-ordered SECOM study, from results/temporal_*.csv.

Run after temporal.py:  python src/temporal_figure.py
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis import CLF_LONG, CLFS, NEUTRAL, RESULTS, TEXT2, TRAIN_C, VAL_C, save

RULE_LABEL = {"accuracy": "Tuned for accuracy", "ap": "Tuned for average precision",
              "recall10": "Tuned for failures in top 10%"}


def main():
    s = pd.read_csv(RESULTS / "temporal_summary.csv").set_index(["arm", "rule", "classifier"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.6), sharey=True, layout="constrained")
    x = np.arange(len(CLFS))
    for ax, (rule, title) in zip(axes, RULE_LABEL.items()):
        t, r = s.loc[("time", rule)].loc[CLFS], s.loc[("random", rule)].loc[CLFS]
        n_fail = t.failures.iloc[0]
        ax.axhspan(100 * t.random_lo.iloc[0] / n_fail, 100 * t.random_hi.iloc[0] / n_fail,
                   color=NEUTRAL, alpha=0.2, lw=0,
                   label="Unranked queue, 95% range (time order)")
        ax.errorbar(x - 0.13, 100 * r.recall,
                    yerr=100 * np.array([r.recall - r.recall_min, r.recall_max - r.recall]),
                    fmt="o", color=VAL_C, elinewidth=1.5,
                    label="Random split (mean, range of 5 repeats)")
        ax.plot(x + 0.13, 100 * t.recall, "D", color=TRAIN_C,
                label="Time order (train on past, rank future)")
        ax.set_title(title)
        ax.set_xticks(x, [CLF_LONG[c].replace(" ", "\n", 1) for c in CLFS], fontsize=7.5,
                      color=TEXT2)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(0, None)
    axes[0].set_ylabel("Failures caught in a 10% queue (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3)
    save(fig, "secom_time_order")


if __name__ == "__main__":
    main()
