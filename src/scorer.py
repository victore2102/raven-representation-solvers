"""Evaluate a solver: which option it chose, how confident it was, and whether its difficulty
profile matches the human one, by problem group.

Input is a results table from harness.run_solver / harness.load_results:
    name, group, ..., correct_answer, human_accuracy, score_1 ... score_8, [extra columns]

    from scorer import evaluate
    report = evaluate("baseline_neighbor")       # prints the tables, returns them in a dict

Or from the shell:
    python src/scorer.py baseline_random baseline_neighbor

Three steps, each usable on its own:
    add_choices(results)        per item: chosen option, correct?, margin (best - 2nd best), tie flag
    accuracy_by_group(scored)   solver vs human accuracy per group, with chance (1/8) for reference
    profile_fit(scored)         per-group gaps + rank correlations of the solver's profile with the human one

Notes on interpretation:
- Margin is the difficulty signal for Solvers B and C: a big margin means the solver was confident
  (item easy for it). For signals where bigger means harder (e.g. Solver A's rule count), pass
  higher_is_easier=False.
- With 4 groups, Spearman rho can only take a few values (-1, -0.8, ..., 1) and a p-value is
  meaningless. Read rho as "does the solver order the groups the way people do"; the per-group gaps
  carry the detail. Item-level analysis is the pooled logistic regression, not this module.
"""
import numpy as np
import pandas as pd

from harness import SCORE_COLS, load_results
from items import GROUP_ORDER

CHANCE = 1 / 8
TIE_TOL = 1e-9  # scores closer than this count as tied


def add_choices(results, tie_break="random", seed=0):
    """Add per-item columns: chosen, correct, margin, tied_top.

    tie_break, when several options share the top score:
      "random" - pick one of the tied options at random (seeded; the default)
      "first"  - lowest-numbered option (plain argmax; biased toward option 1)
      "miss"   - count the item as incorrect (chosen = 0)
    Margin is best minus second-best score, so a tie at the top gives margin 0.
    """
    assert tie_break in ("random", "first", "miss"), f"unknown tie_break: {tie_break}"
    missing = [c for c in SCORE_COLS if c not in results.columns]
    assert not missing, f"results table is missing score columns: {missing}"

    out = results.copy()
    scores = out[SCORE_COLS].to_numpy(dtype=float)
    top = scores.max(axis=1)
    is_top = np.isclose(scores, top[:, None], rtol=0, atol=TIE_TOL)
    n_top = is_top.sum(axis=1)

    rng = np.random.default_rng(seed)
    chosen = np.empty(len(out), dtype=int)
    for i in range(len(out)):
        tied = np.flatnonzero(is_top[i])
        if len(tied) == 1 or tie_break == "first":
            chosen[i] = tied[0] + 1
        elif tie_break == "random":
            chosen[i] = rng.choice(tied) + 1
        else:  # "miss"
            chosen[i] = 0

    second = np.sort(scores, axis=1)[:, -2]
    out["chosen"] = chosen
    out["correct"] = out["chosen"] == out["correct_answer"]
    out["margin"] = np.where(n_top > 1, 0.0, top - second)
    out["tied_top"] = n_top > 1
    return out


def _groups_present(df):
    return [g for g in GROUP_ORDER if g in set(df["group"])]


def accuracy_by_group(scored):
    """Solver accuracy vs human accuracy per group (plus an 'All' row). Needs add_choices first."""
    rows = []
    for g in _groups_present(scored) + ["All"]:
        d = scored if g == "All" else scored[scored["group"] == g]
        rows.append({
            "group": g,
            "n": len(d),
            "solver_accuracy": d["correct"].mean(),
            "human_accuracy": d["human_accuracy"].mean(),
            "chance": CHANCE,
            "ties": int(d["tied_top"].sum()),
        })
    return pd.DataFrame(rows).set_index("group")


def _spearman(a, b):
    a, b = pd.Series(a, dtype=float), pd.Series(b, dtype=float)
    if a.nunique() < 2 or b.nunique() < 2:
        return float("nan")  # undefined when one side is constant
    return float(a.corr(b, method="spearman"))


def profile_fit(scored, signal="margin", higher_is_easier=True):
    """Compare the solver's difficulty profile to the human one, group by group.

    Returns (table, summary):
      table   - per group: n, solver_accuracy, human_accuracy, accuracy_gap (solver - human, same scale),
                mean_signal, and ease (mean_signal oriented so that higher = easier)
      summary - rank correlations across groups, whether the group ordering matches exactly, and the
                mean absolute accuracy gap
    """
    assert signal in scored.columns, f"no '{signal}' column; run add_choices first or check the name"
    groups = _groups_present(scored)
    by = scored.groupby("group")
    table = pd.DataFrame({
        "n": by.size(),
        "solver_accuracy": by["correct"].mean(),
        "human_accuracy": by["human_accuracy"].mean(),
        "mean_signal": by[signal].mean(),
    }).reindex(groups)
    table["accuracy_gap"] = table["solver_accuracy"] - table["human_accuracy"]
    table["ease"] = table["mean_signal"] if higher_is_easier else -table["mean_signal"]

    human_rank = table["human_accuracy"].rank(ascending=False)
    summary = {
        "signal": signal,
        "n_groups": len(groups),
        "rho_accuracy_vs_human": _spearman(table["solver_accuracy"], table["human_accuracy"]),
        "rho_signal_vs_human": _spearman(table["ease"], table["human_accuracy"]),
        "accuracy_order_matches": bool((table["solver_accuracy"].rank(ascending=False) == human_rank).all()),
        "signal_order_matches": bool((table["ease"].rank(ascending=False) == human_rank).all()),
        "mean_abs_accuracy_gap": float(table["accuracy_gap"].abs().mean()),
    }
    cols = ["n", "solver_accuracy", "human_accuracy", "accuracy_gap", "mean_signal", "ease"]
    return table[cols], summary


def evaluate(results, signal="margin", higher_is_easier=True, tie_break="random", seed=0, show=True):
    """Full evaluation of one solver. `results` is a results DataFrame or a saved solver name."""
    name = results if isinstance(results, str) else None
    if name is not None:
        results = load_results(name)
    scored = add_choices(results, tie_break=tie_break, seed=seed)
    acc = accuracy_by_group(scored)
    fit_table, fit_summary = profile_fit(scored, signal=signal, higher_is_easier=higher_is_easier)

    if show:
        title = name or "solver"
        print(f"=== {title} ===")
        print(acc.round(3).to_string())
        print()
        print(fit_table.round(3).to_string())
        print()
        for k, v in fit_summary.items():
            print(f"  {k:24s} {round(v, 3) if isinstance(v, float) else v}")
        print()
    return {"scored": scored, "accuracy": acc, "fit": fit_table, "fit_summary": fit_summary}


if __name__ == "__main__":
    import sys
    for solver_name in sys.argv[1:] or ["baseline_random", "baseline_neighbor"]:
        evaluate(solver_name)
