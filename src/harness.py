"""Run any solver over the items and collect one results row per item.

A solver is any callable

    solver(cells, options) -> scores                     # 8 numbers, higher = better fit
    solver(cells, options) -> {"scores": [...], **extra} # extra per-item values become columns
    solver(cells, options, name=...)                     # optional: receives the item name too

`cells` and `options` are what items.load_item returns (8 + 8 arrays, 100x100). `scores[i]` is the
solver's score for answer option i + 1. Extra values are for difficulty signals that do not come from
the scores (e.g. Solver A's number of rules / hypotheses).

The results table is what scorer.py consumes:

    name, group, subtype, structure, correct_answer, human_accuracy,
    score_1 ... score_8, [extra columns]

The harness deliberately does NOT pick the option or compute accuracy/margins; that is scorer.py's job.
"""
import inspect
import math
import time
from pathlib import Path

import pandas as pd

from items import ROOT, items_table, load_item

RESULTS_DIR = ROOT / "results"
SCORE_COLS = [f"score_{k}" for k in range(1, 9)]


def run_solver(solver, groups=None, names=None, gray_scale=True, verbose=True):
    """Apply `solver` to every item (optionally only some groups / names). Returns a DataFrame."""
    df = items_table(groups)
    if names is not None:
        names = [names] if isinstance(names, str) else list(names)
        missing = set(names) - set(df["name"])
        assert not missing, f"unknown item name(s): {sorted(missing)[:5]}"
        df = df[df["name"].isin(names)].reset_index(drop=True)

    passes_name = "name" in inspect.signature(solver).parameters   # e.g. Solver A's per-item corrections
    rows, t0 = [], time.time()
    for k, item in enumerate(df.itertuples(index=False), 1):
        cells, options = load_item(item.name, gray_scale=gray_scale)
        out = solver(cells, options, name=item.name) if passes_name else solver(cells, options)
        if isinstance(out, dict):
            out = dict(out)
            scores = out.pop("scores")
            extra = out
        else:
            scores, extra = out, {}
        scores = [float(s) for s in scores]
        assert len(scores) == 8, f"{item.name}: solver returned {len(scores)} scores, expected 8"
        assert all(math.isfinite(s) for s in scores), f"{item.name}: non-finite score in {scores}"

        rows.append({
            "name": item.name, "group": item.group, "subtype": item.subtype,
            "structure": item.structure, "correct_answer": int(item.correct_answer),
            "human_accuracy": float(item.accuracy),
            **dict(zip(SCORE_COLS, scores)), **extra,
        })
        if verbose and (k % 200 == 0 or k == len(df)):
            print(f"  {k}/{len(df)} items  ({time.time() - t0:.1f}s)")
    return pd.DataFrame(rows)


def save_results(results, solver_name):
    """Write results to results/<solver_name>.csv and return the path."""
    RESULTS_DIR.mkdir(exist_ok=True)
    path = RESULTS_DIR / f"{solver_name}.csv"
    results.to_csv(path, index=False)
    return path


def load_results(solver_name):
    return pd.read_csv(RESULTS_DIR / f"{solver_name}.csv")
