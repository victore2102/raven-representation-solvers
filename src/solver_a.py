"""Solver A: propositional / rule-based representation (Thagard Ch. 3; Carpenter, Just & Shell, 1990).

Each cell is a symbolic description (shape, shading, orientation, size, number) produced by the perception
front end (`extract_a.py`, plus hand corrections in `overrides.py`). Solver A never sees pixels and never
reads the structure code. It induces one rule per feature by testing hypotheses one at a time, in a fixed
order (Victor's decision; Matzen et al.'s direction codes 1-5, with "constant" checked first):

    1 constant everywhere   2 rows   3 columns   4 ↗ diagonals   5 ↘ diagonals   6 outward progression

Lines follow the generator's geometry (diagonals wrap around; "outward" groups cells by row + col and
needs a progression, so the blank's value is extrapolated, not copied). The first hypothesis that fits a
feature is kept (incremental, one rule at a time, like Carpenter et al.'s models).

Prediction and choice: each rule predicts the blank's value for its feature; each option scores the number
of predicted features it matches. Features with no fitting rule make no prediction.

Logic items: if the attribute rules do not fully explain the matrix, Solver A re-represents each cell as a
SET OF FIGURES (see `figure_sets`) and tests set operations along rows, then columns, in the dataset's
order X = OR, Y = AND, Z = XOR. Choice: the option whose figure set matches the predicted set best.

Difficulty signals (returned as extra columns for the scorer):
  n_hypotheses  hypotheses tested in total until every feature had a rule or ran out (PRIMARY signal)
  n_rules       number of non-constant rules found (equals the relation count when perception is right)
  unresolved    features for which no hypothesis fit
  rep           "attributes" or "figures" (which representation explained the matrix)
"""
import inspect

import cv2
import numpy as np

from extract_a import FILL_PALETTE, Orientation, same_orientation, same_size
from items import CELL_POS, BLANK_POS

FEATURES = ["shape", "shading", "orientation", "size", "number"]
DIRECTION_ORDER = ["constant", "rows", "columns", "diag_ne", "diag_se", "outward"]   # 1 + Matzen codes 1..5

# which "line" a grid position is on, per direction (diagonals wrap around the grid)
LINE = {
    "rows": lambda r, c: r,
    "columns": lambda r, c: c,
    "diag_ne": lambda r, c: (r + c) % 3,      # ↗  (code 3)
    "diag_se": lambda r, c: (r - c) % 3,      # ↘  (code 4)
}
PROGRESSION_FILLS = [255, 229, 178, 118, 64]   # the generator's ordered fill list (white -> black)


def _same(feature):
    return {"orientation": same_orientation, "size": same_size}.get(feature, lambda a, b: a == b)


# ----------------------------------------------------------------------------------------------
# Hypothesis tests: each returns (fits, predicted value for the blank)
# ----------------------------------------------------------------------------------------------

def _test_constant(vals, eq):
    ok = all(eq(vals[0], v) for v in vals[1:])
    return ok, vals[0] if ok else None


def _test_line(vals, eq, key):
    groups = {}
    for (r, c), v in zip(CELL_POS, vals):
        groups.setdefault(key(r, c), []).append(v)
    if not all(all(eq(g[0], v) for v in g[1:]) for g in groups.values()):
        return False, None
    blank_line = groups.get(key(*BLANK_POS))
    return (True, blank_line[0]) if blank_line else (False, None)


def _progress(feature, levels):
    """Next value after levels[0..3] if they form an equal-step progression, else None."""
    if feature == "number":
        d = [b - a for a, b in zip(levels, levels[1:])]
        return levels[-1] + d[0] if d[0] != 0 and len(set(d)) == 1 else None
    if feature == "size":
        d = np.diff(np.log(levels))
        if abs(d[0]) > np.log(1.2) and np.all(np.abs(d - d.mean()) < np.log(1.2)):
            return float(levels[-1] * np.exp(d.mean()))
        return None
    if feature == "shading":
        if not all(x in PROGRESSION_FILLS for x in levels):
            return None
        idx = [PROGRESSION_FILLS.index(x) for x in levels]
        d = [b - a for a, b in zip(idx, idx[1:])]
        nxt = idx[-1] + d[0]
        return PROGRESSION_FILLS[nxt] if d[0] != 0 and len(set(d)) == 1 and 0 <= nxt < len(PROGRESSION_FILLS) else None
    if feature == "orientation":
        period = min(o.period for o in levels)
        if period <= 1:
            return None
        d = [(b.degrees - a.degrees) % period for a, b in zip(levels, levels[1:])]
        if d[0] != 0 and len(set(d)) == 1:
            return Orientation((levels[-1].degrees + d[0]) % period, levels[-1].period, levels[-1].kind)
        return None
    return None                                   # shape has no natural order (A5 never occurs)


def _test_outward(vals, eq, feature):
    levels = {}
    for (r, c), v in zip(CELL_POS, vals):
        levels.setdefault(r + c, []).append(v)
    if not all(all(eq(g[0], v) for v in g[1:]) for g in levels.values()):
        return False, None
    pred = _progress(feature, [levels[k][0] for k in range(4)])
    return (pred is not None), pred


def induce(cells_d, order=None):
    """Search rules feature by feature. Returns {feature: (direction or None, predicted value)}, n_tested.

    order: the hypothesis order (default DIRECTION_ORDER); used for the search-order robustness check."""
    order = order or DIRECTION_ORDER
    rules, n_tested = {}, 0
    for f in FEATURES:
        vals = [d.get(f) for d in cells_d]
        if any(v is None for v in vals):
            rules[f] = (None, None)
            continue
        eq = _same(f)
        found = (None, None)
        for direction in order:
            n_tested += 1
            if direction == "constant":
                ok, pred = _test_constant(vals, eq)
            elif direction == "outward":
                ok, pred = _test_outward(vals, eq, f)
            else:
                ok, pred = _test_line(vals, eq, LINE[direction])
            if ok:
                found = (direction, pred)
                break
        rules[f] = found
    return rules, n_tested


def score_options(rules, opts_d):
    scores = []
    for d in opts_d:
        s = 0
        for f, (direction, pred) in rules.items():
            if direction is not None and d.get(f) is not None and _same(f)(d[f], pred):
                s += 1
        scores.append(s)
    return scores


# ----------------------------------------------------------------------------------------------
# Logic items: cells as sets of figures
# ----------------------------------------------------------------------------------------------

LOGIC_OPS = {"OR": lambda a, b: a | b, "AND": lambda a, b: a & b, "XOR": lambda a, b: a ^ b}
LOGIC_ORDER = ["OR", "AND", "XOR"]          # the dataset's order: X, Y, Z


def _is_crossing(g, figures):
    """Pixels where two or three figures cross are inked whenever ANY of them is: their signature is the
    union (bitwise OR) of those figures' signatures. Such groups are crossings, not figures."""
    from itertools import combinations
    parts = [h for h in figures if h != g and (h & g) == h]
    for k in (2, 3):
        for combo in combinations(parts, k):
            u = 0
            for h in combo:
                u |= h
            if u == g:
                return True
    return False


def figure_sets(cells, options, min_pixels=40, present=0.5):
    """Decompose an overlay item into figures without knowing their shapes.

    A figure is drawn in some cells and not others, so all its ink pixels share the same signature:
    "inked in cells i, j, k". Each signature shared by >= min_pixels pixels is one figure, except crossing
    points (see `_is_crossing`). A cell's
    representation is the set of figures whose pixels it contains; an option contains a figure if at least
    `present` of that figure's pixels are inked in it (options are pixel-aligned with the cells). An option
    with substantial ink where no matrix figure is drawn also contains an "unknown" figure.
    Returns (cell_sets[8], option_sets[8], n_figures).
    """
    ink = np.stack([c < 250 for c in cells])                  # 8 x H x W
    any_ink = ink.any(axis=0)
    sig = np.packbits(ink, axis=0)[0]                          # one byte per pixel: which cells have ink
    vals, counts = np.unique(sig[any_ink], return_counts=True)
    figures = [int(v) for v, n in zip(vals, counts) if n >= min_pixels]
    figures = [g for g in figures if not _is_crossing(g, figures)]
    masks = [(sig == v) & any_ink for v in figures]
    cell_sets = [frozenset(j for j, m in enumerate(masks) if ink[i][m].mean() >= present) for i in range(8)]
    opt_ink = [o < 250 for o in options]
    known = cv2.dilate(any_ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    opt_sets = []
    for oi in opt_ink:
        s = {j for j, m in enumerate(masks) if oi[m].mean() >= present}
        if (oi & ~known).sum() >= min_pixels:      # ink where no matrix figure is drawn: a new figure
            s.add("unknown")
        opt_sets.append(frozenset(s))
    return cell_sets, opt_sets, len(figures)


def induce_logic(cell_sets):
    """Test set operations on rows, then columns. Returns (op, direction, predicted set) or None, n_tested."""
    c = cell_sets
    n = 0
    for direction, triples, apply_to in [("rows", [(0, 1, 2), (3, 4, 5)], (6, 7)),
                                         ("columns", [(0, 3, 6), (1, 4, 7)], (2, 5))]:
        for op in LOGIC_ORDER:
            n += 1
            f = LOGIC_OPS[op]
            if all(f(c[a], c[b]) == c[t] for a, b, t in triples):
                return (op, direction, f(c[apply_to[0]], c[apply_to[1]])), n
    return None, n


def _jaccard(a, b):
    return 1.0 if not a and not b else len(a & b) / len(a | b)


# ----------------------------------------------------------------------------------------------
# The solver
# ----------------------------------------------------------------------------------------------

def solve_item(cells, options, cells_d, opts_d, order=None):
    """Full Solver A on one item, given perception output. Returns the harness dict."""
    rules, n_attr = induce(cells_d, order)
    unresolved = [f for f, (d, _) in rules.items() if d is None]
    n_rules = sum(1 for d, _ in rules.values() if d not in (None, "constant"))
    out = {"n_hypotheses": n_attr, "n_rules": n_rules, "unresolved": len(unresolved), "rep": "attributes",
           "rules": ";".join(f"{f}:{d}" for f, (d, _) in rules.items())}
    if not unresolved:
        out["scores"] = score_options(rules, opts_d)
        return out

    # attribute rules don't explain the matrix: re-represent cells as sets of figures (logic)
    cell_sets, opt_sets, n_fig = figure_sets(cells, options)
    found, n_logic = induce_logic(cell_sets) if n_fig >= 2 else (None, 0)
    out["n_hypotheses"] = n_attr + n_logic
    if found is not None:
        op, direction, pred = found
        out.update({"scores": [_jaccard(pred, s) for s in opt_sets], "rep": "figures", "n_rules": 1,
                    "unresolved": 0, "rules": f"logic:{op}:{direction}"})
    else:                                    # nothing fits: fall back to the partial attribute rules
        out["scores"] = score_options(rules, opts_d)
    return out


def make_solver_a(corrected=True, order=None):
    """Solver A for harness.run_solver. corrected=True applies hand corrections from overrides.py.
    order: alternative hypothesis order (robustness check only; default = Victor's order)."""
    from extract_a import describe_item
    from overrides import describe_item_fixed

    def solve(cells, options, name=None):
        if corrected and name is not None:
            cells_d, opts_d = describe_item_fixed(name, cells, options)
        else:
            cells_d, opts_d = describe_item(cells, options)
        return solve_item(cells, options, cells_d, opts_d, order)
    return solve
