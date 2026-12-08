"""Turn results/*.csv into the report's figures (figures/) and LaTeX tables (report/tables/).

Run after experiment.py:  python src/analysis.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import hypergeom  # noqa: E402

from data import describe  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS, FIGS, TABLES = ROOT / "results", ROOT / "figures", ROOT / "report" / "tables"

DATASETS = ["SECOM", "Adult", "Letter"]
CLFS = ["LR", "KNN", "DT", "RF", "BST"]
CLF_LONG = {"LR": "Logistic regression", "KNN": "k-nearest neighbors", "DT": "Decision tree",
            "RF": "Random forest", "BST": "Gradient boosting"}
FRACS = [0.2, 0.5, 0.8]
PART_LABEL = {0.2: "20/80", 0.5: "50/50", 0.8: "80/20"}
BUDGET = 0.10

# Validated categorical palette (fixed order, colour follows the classifier),
# with a marker per classifier as secondary encoding.
COLOR = dict(zip(CLFS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
MARKER = dict(zip(CLFS, ["o", "s", "^", "D", "v"]))
TEXT, TEXT2, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
TRAIN_C, VAL_C = "#257de0", "#f47230"
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT,
    "axes.titlecolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "lines.linewidth": 2, "lines.markersize": 6, "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def tex(s: str) -> str:
    s = str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("$", r"\$")
    return s.replace(">", r"$>$").replace("<", r"$<$")


def save(fig, name):
    FIGS.mkdir(exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def short_params(clf: str, params: str) -> str:
    p = json.loads(params)
    if clf == "LR":
        return f"C={p['C']:g}"
    if clf == "KNN":
        return f"k={p['n_neighbors']},{'u' if p['weights'] == 'uniform' else 'd'}"
    if clf == "DT":
        return f"d={p['max_depth'] if p['max_depth'] is not None else 'full'},l={p['min_samples_leaf']}"
    if clf == "RF":
        return f"m={p['max_features']},l={p['min_samples_leaf']}"
    if clf == "BST":
        return f"L={p['max_leaf_nodes']},lr={p['learning_rate']:g}"
    return params


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def table_datasets():
    d = describe()
    lines = [r"\begin{tabular}{lrrrrrl}", r"\toprule",
             r"Dataset & Rows & Raw feat. & Categorical & Positives & Pos. rate & Positive class \\",
             r"\midrule"]
    for r in d.itertuples():
        lines.append(f"{r.dataset} & {r.rows:,} & {r.raw_features} & {r.categorical} & "
                     f"{r.positives:,} & {100 * r.positive_rate:.1f}\\% & {tex(r.positive_class)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "datasets.tex").write_text("\n".join(lines))
    return d


def summarize(runs):
    g = runs.groupby(["dataset", "train_frac", "classifier"])
    s = g.agg(train=("train_acc", "mean"), train_sd=("train_acc", "std"),
              val=("val_acc", "mean"), val_sd=("val_acc", "std"),
              test=("test_acc", "mean"), test_sd=("test_acc", "std"),
              auc=("test_auc", "mean"), auc_sd=("test_auc", "std"),
              majority=("majority_test_acc", "mean")).reset_index()
    return s


def table_accuracy(s, runs):
    """Main results table: train / validation / test accuracy, test AUC, chosen settings."""
    lines = [r"\begin{tabular}{llcccccl}", r"\toprule",
             r"Data & Split & Classifier & Train acc. & Val. acc. & Test acc. & Test AUC & Chosen settings (trials 1/2/3) \\",
             r"\midrule"]
    for ds in DATASETS:
        for frac in FRACS:
            sub = s[(s.dataset == ds) & (s.train_frac == frac)].set_index("classifier")
            best = sub.test.max()
            for i, clf in enumerate(CLFS):
                r = sub.loc[clf]
                chosen = runs[(runs.dataset == ds) & (runs.train_frac == frac) &
                              (runs.classifier == clf)].sort_values("trial")
                ps = " / ".join(short_params(clf, p) for p in chosen.params)
                test = f"{r.test:.3f}$\\pm${r.test_sd:.3f}"
                if np.isclose(r.test, best):
                    test = r"\textbf{" + test + "}"
                lead = f"{ds} & {PART_LABEL[frac]}" if i == 0 else " & "
                lines.append(f"{lead} & {clf} & {r.train:.3f} & {r.val:.3f} & {test} & "
                             f"{r.auc:.3f} & \\scriptsize {tex(ps)} \\\\")
            maj = sub.majority.iloc[0]
            lines.append(f" & & \\textit{{majority}} & & & {maj:.3f} & 0.500 & \\\\")
            if not (ds == DATASETS[-1] and frac == FRACS[-1]):
                lines.append(r"\midrule" if frac == FRACS[-1] else r"\cmidrule(lr){2-8}")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "accuracy.tex").write_text("\n".join(lines))


def rank_frame(s, metric):
    s = s.copy()
    s["rank"] = s.groupby(["dataset", "train_frac"])[metric].rank(ascending=False, method="min")
    return s


def table_ranks(s):
    ra, ru = rank_frame(s, "test"), rank_frame(s, "auc")
    cols = [(ds, f) for ds in DATASETS for f in FRACS]
    lines = [r"\begin{tabular}{l" + "c" * len(cols) + "cc}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{3}}{{c}}{{{ds}}}" for ds in DATASETS)
             + r" & \multicolumn{2}{c}{Mean rank} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-12}",
             "Classifier & " + " & ".join(PART_LABEL[f] for _, f in cols) + r" & Acc. & AUC \\",
             r"\midrule"]
    mean_a = ra.groupby("classifier")["rank"].mean()
    mean_u = ru.groupby("classifier")["rank"].mean()
    for clf in mean_a.sort_values().index:
        cells = []
        for ds, f in cols:
            v = ra[(ra.dataset == ds) & (ra.train_frac == f) & (ra.classifier == clf)]["rank"].iloc[0]
            cells.append(f"{v:.0f}")
        lines.append(f"{CLF_LONG[clf]} & " + " & ".join(cells)
                     + f" & {mean_a[clf]:.2f} & {mean_u[clf]:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "ranks.tex").write_text("\n".join(lines))
    return ra, mean_a, mean_u


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def fig_test_vs_partition(s):
    """Comparison (a) and (b): test accuracy and AUC vs training fraction."""
    fig, axes = plt.subplots(2, len(DATASETS), figsize=(3.4 * len(DATASETS), 5.6), sharex=True, squeeze=False)
    for col, ds in enumerate(DATASETS):
        for row, (metric, sd, ylab) in enumerate((("test", "test_sd", "Test accuracy"),
                                                 ("auc", "auc_sd", "Test ROC AUC"))):
            ax = axes[row, col]
            sub = s[s.dataset == ds]
            for clf in CLFS:
                c = sub[sub.classifier == clf].sort_values("train_frac")
                ax.errorbar(100 * c.train_frac, c[metric], yerr=c[sd], color=COLOR[clf],
                            marker=MARKER[clf], capsize=3, label=CLF_LONG[clf],
                            markeredgecolor="white", markeredgewidth=0.8)
            if metric == "test":
                maj = sub.groupby("train_frac").majority.mean()
                ax.plot(100 * maj.index, maj.values, ls="--", color=TEXT, lw=1.2,
                        label="Majority class (always predict it)", zorder=5)
                ax.set_title(ds)
            ax.set_xticks([20, 50, 80])
            if col == 0:
                ax.set_ylabel(ylab)
            if row == 1:
                ax.set_xlabel("Training share of data (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.03))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "test_vs_partition")


def fig_rank_heatmap(ra, mean_a):
    order = list(mean_a.sort_values().index)
    cols = [(ds, f) for ds in DATASETS for f in FRACS]
    M = np.array([[ra[(ra.dataset == ds) & (ra.train_frac == f) & (ra.classifier == c)]["rank"].iloc[0]
                   for ds, f in cols] for c in order])
    fig, ax = plt.subplots(figsize=(8.2, 2.9))
    cmap = matplotlib.colors.ListedColormap([SEQ[6], SEQ[4], SEQ[3], SEQ[1], SEQ[0]])
    ax.imshow(M, cmap=cmap, vmin=0.5, vmax=5.5, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] <= 2 else TEXT)
    ax.set_xticks(range(len(cols)), [f"{ds}\n{PART_LABEL[f]}" for ds, f in cols])
    ax.set_yticks(range(len(order)), [f"{CLF_LONG[c]}  (mean {mean_a[c]:.2f})" for c in order])
    ax.set_xticks(np.arange(-0.5, len(cols)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(order)), minor=True)
    ax.grid(False)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0)
    for x in (2.5, 5.5):
        ax.axvline(x, color="white", lw=5)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_title("Test-accuracy rank per dataset and split (1 = best; ties share the best rank)",
                 loc="left")
    save(fig, "rank_heatmap")


def _curve(cv, clf, xkey, fixed):
    sub = cv[cv.classifier == clf].copy()
    P = sub.params.map(json.loads)
    keep = np.ones(len(sub), bool)
    for k, v in fixed.items():
        keep &= P.map(lambda p: p[k] == v).to_numpy()
    sub = sub[keep]
    sub["x"] = P[keep].map(lambda p: p[xkey])
    if xkey == "max_depth":
        sub["x"] = sub["x"].fillna(32).astype(float)    # unlimited depth plotted at 32
    # mean over folds, then mean/sd over trials
    per_trial = sub.groupby(["trial", "x"])[["train_acc", "val_acc"]].mean().reset_index()
    return per_trial.groupby("x")[["train_acc", "val_acc"]].agg(["mean", "std"])


CURVES = {
    "LR": ("C", {}, "Inverse regularization C", True),
    "KNN": ("n_neighbors", {"weights": "uniform"}, "Neighbors k (uniform votes)", True),
    "DT": ("max_depth", {"min_samples_leaf": 1}, "Max depth (32 = unlimited), leaf 1", False),
    "RF": ("max_features", {"min_samples_leaf": 1}, "Features per split m, leaf 1", True),
    "BST": ("learning_rate", {"max_leaf_nodes": 8}, "Learning rate, 8 leaves", True),
}


def fig_hyper_curves(cv, frac=0.8):
    cv = cv[cv.train_frac == frac]
    fig, axes = plt.subplots(len(CLFS), len(DATASETS), figsize=(3.2 * len(DATASETS) + 0.5, 12), squeeze=False)
    for i, clf in enumerate(CLFS):
        xkey, fixed, xlab, logx = CURVES[clf]
        for j, ds in enumerate(DATASETS):
            ax = axes[i, j]
            c = _curve(cv[cv.dataset == ds], clf, xkey, fixed)
            x = c.index.to_numpy(float)
            for key, color, lab, ls in (("train_acc", TRAIN_C, "Training folds", "-"),
                                        ("val_acc", VAL_C, "Validation folds", "--")):
                m, sd = c[(key, "mean")].to_numpy(), c[(key, "std")].fillna(0).to_numpy()
                ax.plot(x, m, color=color, ls=ls, marker="o" if key == "train_acc" else "s",
                        markersize=4, label=lab)
                ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.15, lw=0)
            best = x[np.argmax(c[("val_acc", "mean")].to_numpy())]
            ax.axvline(best, color=NEUTRAL, lw=1, ls=":")
            if logx:
                ax.set_xscale("log")
                ax.minorticks_off()
                ticks = x if len(x) <= 6 else x[::2]
                ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
            if i == 0:
                ax.set_title(ds)
            if j == 0:
                ax.set_ylabel(f"{clf}\naccuracy")
            ax.set_xlabel(xlab, fontsize=8)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    save(fig, "hyperparameter_curves")


def fig_generalization_gap(s, frac=0.8):
    """Train vs validation vs test accuracy of the chosen setting (dot plot: the axis
    does not start at zero, so bars would exaggerate the gaps)."""
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(3.4 * len(DATASETS), 3.2), squeeze=False)
    axes = axes[0]
    marks = (("train", "#9dc8f7", "o", "Train (refit on whole training split)"),
             ("val", "#338ced", "s", "Validation (mean of 5 CV folds)"),
             ("test", "#0e3d7e", "D", "Test"))
    for j, ds in enumerate(DATASETS):
        ax = axes[j]
        sub = s[(s.dataset == ds) & (s.train_frac == frac)].set_index("classifier").loc[CLFS]
        x = np.arange(len(CLFS))
        for i in x:
            ax.plot([i, i], [sub[["train", "val", "test"]].iloc[i].min(),
                             sub[["train", "val", "test"]].iloc[i].max()],
                    color=GRID, lw=3, zorder=1)
        for k, (col, color, marker, lab) in enumerate(marks):
            ax.scatter(x + (k - 1) * 0.12, sub[col], color=color, marker=marker, s=40,
                       edgecolor="white", linewidth=0.8, label=lab, zorder=3)
        ax.set_xticks(x, CLFS)
        ax.set_xlim(-0.5, len(CLFS) - 0.5)
        ax.set_title(f"{ds}, {PART_LABEL[frac]}")
        ax.grid(axis="x", visible=False)
        if j == 0:
            ax.set_ylabel("Accuracy")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, "train_val_test")


# ---------------------------------------------------------------------------
# SECOM inspection study
# ---------------------------------------------------------------------------
def queue_order(scores, seed):
    """Rank units by descending score; equal scores are broken by a seeded,
    label-independent random key that is shared by every model."""
    key = np.random.default_rng(seed).permutation(len(scores))
    return np.lexsort((key, -scores))


def inspection(sc, runs):
    rows, curves = [], {}
    for (frac, trial), g in sc.groupby(["train_frac", "trial"]):
        y = g.y.to_numpy()
        n, n_fail = len(y), int(y.sum())
        budget = int(np.floor(BUDGET * n))
        seed = 7 + 1000 * trial + int(round(100 * frac))
        exp_random = budget * n_fail / n
        lo, hi = hypergeom(n, n_fail, budget).interval(0.95)
        acc = runs[(runs.dataset == "SECOM") & (runs.train_frac == frac) &
                   (runs.trial == trial)].set_index("classifier")
        for clf in CLFS:
            order = queue_order(g[clf].to_numpy(), seed)
            caught = int(y[order[:budget]].sum())
            rows.append({"train_frac": frac, "trial": trial, "classifier": clf,
                         "n_test": n, "failures": n_fail, "budget": budget,
                         "caught": caught, "missed": n_fail - caught,
                         "false_alarms": budget - caught,
                         "recall": caught / n_fail, "precision": caught / budget,
                         "random_expected": exp_random, "random_lo": lo, "random_hi": hi,
                         "test_acc": acc.loc[clf, "test_acc"],
                         "always_pass_acc": acc.loc[clf, "majority_test_acc"]})
            frac_caught = np.concatenate([[0], np.cumsum(y[order])]) / n_fail
            curves.setdefault((frac, clf), []).append(np.interp(np.linspace(0, 1, 201),
                                                                np.arange(n + 1) / n, frac_caught))
    insp = pd.DataFrame(rows)
    insp.to_csv(RESULTS / "secom_inspection.csv", index=False)
    return insp, curves


def fig_inspection_curves(curves, insp):
    grid = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5), sharey=True)
    for j, frac in enumerate(FRACS):
        ax = axes[j]
        ax.plot([0, 100], [0, 100], ls="--", color=NEUTRAL, lw=1.5, label="Random review")
        for clf in CLFS:
            m = np.mean(curves[(frac, clf)], axis=0)
            ax.plot(100 * grid, 100 * m, color=COLOR[clf], label=CLF_LONG[clf])
            k = 20   # marker at the 10% budget
            ax.plot(100 * grid[k], 100 * m[k], marker=MARKER[clf], color=COLOR[clf],
                    markeredgecolor="white", markersize=7)
        ax.axvline(100 * BUDGET, color=TEXT2, lw=1, ls=":")
        sub = insp[insp.train_frac == frac]
        ax.set_title(f"{PART_LABEL[frac]} split: {int(sub.failures.mean())} test failures, "
                     f"queue {int(sub.budget.mean())}", fontsize=9)
        ax.set_xlim(0, 50)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Units reviewed (% of test units)")
        if j == 0:
            ax.set_ylabel("Failures caught (% of all failures)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout()
    save(fig, "secom_inspection_curves")


def fig_accuracy_vs_catch(insp):
    """Does the accuracy winner catch the most failures? Mean over trials per split.
    Accuracy is drawn as dots (its axis does not start at zero); failures caught as
    zero-based bars."""
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FormatStrFormatter, MaxNLocator
    agg = insp.groupby(["train_frac", "classifier"]).agg(
        acc=("test_acc", "mean"), asd=("test_acc", "std"),
        recall=("recall", "mean"), rsd=("recall", "std"),
        always=("always_pass_acc", "mean"), rnd=("random_expected", "sum"),
        fail=("failures", "sum")).reset_index()
    fig, axes = plt.subplots(2, 3, figsize=(10, 5.4))
    y = np.arange(len(CLFS))[::-1]
    for j, frac in enumerate(FRACS):
        sub = agg[agg.train_frac == frac].set_index("classifier").loc[CLFS]
        ax = axes[0, j]
        ax.axvline(sub.always.iloc[0], color=TEXT, lw=1.2, ls="--")
        for yi, c in zip(y, CLFS):
            ax.errorbar(sub.loc[c, "acc"], yi, xerr=sub.loc[c, "asd"], fmt=MARKER[c],
                        color=COLOR[c], markersize=8, markeredgecolor="white",
                        ecolor=TEXT2, capsize=2, lw=1)
            ax.annotate(f"{sub.loc[c, 'acc']:.3f}", (sub.loc[c, "acc"], yi),
                        xytext=(0, 7), textcoords="offset points", ha="center",
                        fontsize=7.5, color=TEXT,
                        bbox={"fc": "white", "ec": "none", "pad": 0.6})
        ax.set_xlim(0.915, 0.940)
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%.3f"))
        ax.set_ylim(-0.6, len(CLFS) - 0.3)
        ax.set_yticks(y, CLFS)
        ax.set_title(f"{PART_LABEL[frac]} split: test accuracy", fontsize=9)
        ax.grid(axis="y", visible=False)
        ax = axes[1, j]
        ax.barh(y, 100 * sub.recall, xerr=100 * sub.rsd, color=[COLOR[c] for c in CLFS],
                height=0.6, error_kw={"ecolor": TEXT2, "capsize": 2, "lw": 1})
        rnd = 100 * sub.rnd.iloc[0] / sub.fail.iloc[0]
        ax.axvline(rnd, color=TEXT, lw=1.2, ls=":")
        ax.set_yticks(y, CLFS)
        ax.set_xlim(0, 50)
        ax.set_title(f"{PART_LABEL[frac]} split: failures caught in 10% queue (%)", fontsize=9)
        ax.grid(axis="y", visible=False)
        for yi, v, sd in zip(y, sub.recall, sub.rsd):
            ax.text(100 * (v + sd) + 1, yi, f"{100 * v:.1f}", va="center", fontsize=7.5, color=TEXT)
    handles = [Line2D([], [], color=TEXT, ls="--", lw=1.2, label="Always-pass accuracy"),
               Line2D([], [], color=TEXT, ls=":", lw=1.2, label="Random 10% queue (expected)"),
               Line2D([], [], color=TEXT2, lw=1, label="Error bar: SD over 3 trials")]
    fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, "secom_accuracy_vs_catch")
    return agg


def table_inspection(insp):
    lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
             r"Split & Classifier & Test acc. & Caught / failures (trials 1, 2, 3) & Recall & Precision & Missed & False alarms & Rank (acc / catch) \\",
             r"\midrule"]
    insp = insp.copy()
    insp["acc_rank"] = insp.groupby(["train_frac", "trial"]).test_acc.rank(ascending=False, method="min")
    insp["catch_rank"] = insp.groupby(["train_frac", "trial"]).caught.rank(ascending=False, method="min")
    for frac in FRACS:
        sub = insp[insp.train_frac == frac]
        for i, clf in enumerate(CLFS):
            c = sub[sub.classifier == clf].sort_values("trial")
            counts = ", ".join(f"{a}/{b}" for a, b in zip(c.caught, c.failures))
            lead = f"{PART_LABEL[frac]}" if i == 0 else ""
            lines.append(f"{lead} & {clf} & {c.test_acc.mean():.3f} & {counts} & "
                         f"{100 * c.recall.mean():.1f}\\% & {100 * c.precision.mean():.1f}\\% & "
                         f"{c.missed.mean():.1f} & {c.false_alarms.mean():.1f} & "
                         f"{c.acc_rank.mean():.1f} / {c.catch_rank.mean():.1f} \\\\")
        r = sub.drop_duplicates("trial").sort_values("trial")
        rnd = ", ".join(f"{e:.1f} [{lo:.0f}--{hi:.0f}]" for e, lo, hi in
                        zip(r.random_expected, r.random_lo, r.random_hi))
        lines.append(f" & \\textit{{random}} & {r.always_pass_acc.mean():.3f}$^\\dagger$ & "
                     f"\\scriptsize {rnd} & {100 * BUDGET:.1f}\\% & "
                     f"{100 * (r.failures / r.n_test).mean():.1f}\\% & & & \\\\")
        lines.append(f" & \\multicolumn{{8}}{{l}}{{\\scriptsize Queue length "
                     f"{', '.join(str(b) for b in r.budget)} of {', '.join(str(n) for n in r.n_test)} test units.}} \\\\")
        if frac != FRACS[-1]:
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TABLES / "inspection.tex").write_text("\n".join(lines))
    return insp


def main():
    global DATASETS
    TABLES.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(RESULTS / "runs.csv")
    cv = pd.read_csv(RESULTS / "cv_scores.csv")
    DATASETS = [d for d in DATASETS if d in set(runs.dataset)]   # allows partial runs
    s = summarize(runs)
    s.to_csv(RESULTS / "summary.csv", index=False)
    table_datasets()
    table_accuracy(s, runs)
    ra, mean_a, mean_u = table_ranks(s)
    fig_test_vs_partition(s)
    fig_rank_heatmap(ra, mean_a)
    fig_hyper_curves(cv)
    fig_generalization_gap(s)
    print("Mean test-accuracy rank:", mean_a.sort_values().round(2).to_dict())
    print("Mean AUC rank:", mean_u.sort_values().round(2).to_dict())
    sc_path = RESULTS / "secom_test_scores.csv"
    if sc_path.exists():
        insp, curves = inspection(pd.read_csv(sc_path), runs)
        fig_inspection_curves(curves, insp)
        fig_accuracy_vs_catch(insp)
        insp = table_inspection(insp)
        print(insp.groupby(["train_frac", "classifier"])[["caught", "failures", "recall", "acc_rank", "catch_rank"]].mean().round(3))


if __name__ == "__main__":
    main()
