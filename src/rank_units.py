"""Train on past units, then rank new ones and write an inspection queue.

  python src/rank_units.py example --out data/example
  python src/rank_units.py train data/example/history.csv --out data/example/model.joblib
  python src/rank_units.py rank data/example/new.csv --model data/example/model.joblib \\
      --budget 10 --out data/example/queue.csv

Input is a CSV with one row per unit. Three column names are special; every other
column is read as a numeric sensor, and blank cells are missing readings:
  failed  1 = failed, 0 = passed. Required to train. When ranking it is never used to
          rank, only to report how many failures the queue caught.
  time    optional, such as 2008-09-01 14:30. Without it, history rows must already be
          in order, oldest first, because tuning always validates on later units.
  unit    optional name, copied to the queue.

Settings are tuned as in the study: four time-ordered folds, choosing the setting that
catches the most failures in a 10% queue.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit

from analysis import CLF_LONG, queue_order
from experiment import CLASSIFIERS, build, grid_for, positive_score, preprocessor
from temporal import INNER_FOLDS, load_secom_in_time_order, tune, walk_forward

SPECIAL = ["unit", "time", "failed"]
RULE = "recall10"
CAUTION = """\
Read this first: this tool demonstrates a study, and is not ready to run a production
line. In time order a 10% queue caught about 17% of failures on average, against 26% when
time was shuffled away and 10% with no ranking. See README.md. The risk score orders
units; it is not a failure probability. Model files can run code when opened, so only
rank with a model file you trust."""


class InputError(Exception):
    """A problem with the user's files or options, shown without a traceback."""


def read_units(path):
    try:
        df = pd.read_csv(path)
    except (OSError, UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
        raise InputError(f"cannot read {path}: {e}") from e
    if df.empty:
        raise InputError(f"{path} has no units")
    if "time" in df:
        try:
            df["time"] = pd.to_datetime(df["time"])
        except (ValueError, TypeError) as e:
            raise InputError(f"{path}: cannot read the time column: {e}") from e
        if df["time"].isna().any():
            raise InputError(f"{path}: some units have no time")
    if "failed" in df and not df["failed"].isin([0, 1]).all():
        raise InputError(f"{path}: the failed column must hold only 0 and 1")
    return df


def sensors(df, columns, path):
    text = [c for c in columns if not pd.api.types.is_numeric_dtype(df[c])]
    if text:
        raise InputError(f"{path}: not numeric: {', '.join(text[:5])}")
    if np.isinf(df[columns].to_numpy(dtype=float)).any():
        raise InputError(f"{path}: sensor readings include infinite values")
    return df[columns].astype(float)


def train(history, name="RF", seed=0, path="history"):
    """Tune and fit one model on past units; returns everything needed to rank."""
    if "failed" not in history:
        raise InputError(f"{path}: training needs a failed column")
    if "time" in history:
        history = history.sort_values("time", kind="stable").reset_index(drop=True)
    columns = [c for c in history.columns if c not in SPECIAL]
    if not columns:
        raise InputError(f"{path}: no sensor columns")
    X, y = sensors(history, columns, path), history["failed"].to_numpy().astype(int)
    if len(y) <= INNER_FOLDS:
        raise InputError(f"{path}: too few units to tune on")

    splits = list(TimeSeriesSplit(n_splits=INNER_FOLDS).split(X))
    if any(not 0 < y[part].sum() < len(part) for split in splits for part in split):
        raise InputError(f"{path}: each of the {INNER_FOLDS} time-ordered tuning folds needs both "
                         "failed and passed units, so use a longer history")
    folds = []
    for a, b in splits:
        pre = preprocessor([], columns).fit(X.iloc[a])
        folds.append((pre.transform(X.iloc[a]), y[a], pre.transform(X.iloc[b]), y[b]))
    pre = preprocessor([], columns).fit(X)
    Z = pre.transform(X)
    # A short history cannot support the largest neighborhoods.
    grid = [p for p in grid_for(name, Z.shape[1])
            if p.get("n_neighbors", 1) <= len(splits[0][0])]
    params = grid[tune(name, grid, folds, seed)[RULE]]
    return {"classifier": name, "params": params, "seed": seed, "columns": columns,
            "preprocessor": pre, "model": build(name, params, seed, Z.shape[1]).fit(Z, y),
            "units": len(y), "failures": int(y.sum()),
            "last_time": history["time"].iloc[-1] if "time" in history else None}


def rank(units, bundle, budget, path="units"):
    """All units, riskiest first; `inspect` is 1 for those within the budget (percent)."""
    missing = [c for c in bundle["columns"] if c not in units]
    if missing:
        raise InputError(f"{path}: {len(missing)} sensors the model needs are missing, "
                         f"such as {', '.join(missing[:5])}")
    size = int(np.floor(budget * len(units) / 100 + 1e-9))
    if size == 0:
        raise InputError(f"a {budget:g}% budget of {len(units)} units is less than one inspection")
    Z = bundle["preprocessor"].transform(sensors(units, bundle["columns"], path))
    score = positive_score(bundle["model"], Z)
    order = queue_order(score, bundle["seed"])
    out = pd.DataFrame({"rank": np.arange(1, len(units) + 1), "row": order + 1})
    for c in ("unit", "time"):
        if c in units:
            out[c] = units[c].to_numpy()[order]
    out["risk_score"] = score[order]
    out["inspect"] = (out["rank"] <= size).astype(int)
    return out


def write_csv(df, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def run_example(args):
    X, y, t, _ = load_secom_in_time_order()
    before, block = walk_forward(len(y))[args.block - 1]
    head = pd.DataFrame({"unit": [f"unit-{i + 1:04d}" for i in range(len(y))],
                         "time": t, "failed": y})
    df = pd.concat([head, X], axis=1)
    for name, rows in (("history", before), ("new", block)):
        path = Path(args.out) / f"{name}.csv"
        write_csv(df.iloc[rows], path)
        print(f"wrote {path}: {len(rows)} units, {y[rows].sum()} failed")


def run_train(args):
    bundle = train(read_units(args.history), args.classifier, args.seed, args.history)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    print(f"trained {CLF_LONG[args.classifier]} on {bundle['units']} units, "
          f"{bundle['failures']} failed; chosen settings {bundle['params']}")
    print(f"wrote {args.out}")


def run_rank(args):
    if not Path(args.model).is_file():
        raise InputError(f"no model file at {args.model}")
    bundle = joblib.load(args.model)
    if not isinstance(bundle, dict) or "preprocessor" not in bundle:
        raise InputError(f"{args.model} was not written by the train command")
    units = read_units(args.units)
    ranked = rank(units, bundle, args.budget, args.units)
    if bundle["last_time"] is not None and "time" in units:
        early = int((units["time"] < bundle["last_time"]).sum())
        if early:
            print(f"warning: {early} units are older than the end of the training history, so "
                  "this does not show how the model does on future units", file=sys.stderr)
    size = int(ranked.inspect.sum())
    write_csv(ranked if args.all else ranked[ranked.inspect == 1], args.out)
    print(f"inspect {size} of {len(units)} units; wrote {args.out}")
    if "failed" in units:
        failed = units["failed"].to_numpy()
        caught = failed[ranked.row[:size] - 1].sum()
        print(f"the queue holds {caught} of {failed.sum()} failures; picking at random would "
              f"average {size * failed.mean():.1f}")


def percent(text):
    value = float(text)
    if not 0 < value <= 100:
        raise argparse.ArgumentTypeError("must be above 0 and at most 100")
    return value


def parser():
    top = argparse.ArgumentParser(
        prog="rank_units.py", description=__doc__, epilog=CAUTION,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = top.add_subparsers(dest="command", required=True)

    def command(name, run, text):
        p = sub.add_parser(name, help=text, description=text, epilog=CAUTION,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
        p.set_defaults(run=run)
        return p

    p = command("example", run_example, "write example files from the SECOM data")
    p.add_argument("--out", default="data/example", help="folder (default: %(default)s)")
    p.add_argument("--block", type=int, choices=range(1, 7), default=1,
                   help="which of the study's six test blocks is new (default: %(default)s)")

    p = command("train", run_train, "fit a model on past units and save it")
    p.add_argument("history", help="CSV of past units with a failed column")
    p.add_argument("--out", required=True, help="model file to write")
    p.add_argument("--classifier", choices=CLASSIFIERS, default="RF",
                   help=", ".join(f"{c} = {CLF_LONG[c]}" for c in CLASSIFIERS)
                   + " (default: %(default)s)")
    p.add_argument("--seed", type=int, default=0, help="random seed (default: %(default)s)")

    p = command("rank", run_rank, "rank new units and write the inspection queue")
    p.add_argument("units", help="CSV of new units with the same sensors")
    p.add_argument("--model", required=True, help="model file from the train command")
    p.add_argument("--budget", type=percent, default=10.0, metavar="PERCENT",
                   help="share of units to inspect, in percent (default: 10)")
    p.add_argument("--out", required=True, help="queue CSV to write")
    p.add_argument("--all", action="store_true",
                   help="write every unit, with inspect = 1 for the queue")
    return top


def main(argv=None):
    args = parser().parse_args(argv)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", message="Skipping features without any observed")
    try:
        args.run(args)
    except InputError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
