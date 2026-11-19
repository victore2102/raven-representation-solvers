"""Validate an attribute extractor against the structure codes, over every non-logic item.

The structure code says which features vary and how, so a correct extractor must produce values that
obey it. This uses the codes only to CHECK extraction; Solver A itself must never read them.

Your extractor:

    extract(cell) -> {"shape": ..., "shading": ..., "orientation": ..., "size": ..., "number": ...}

`cell` is one 100x100 grayscale crop. Return None (or leave a key out) for features you have not built
yet; they are skipped. Values must support equality for all features, and ordering (<) for shading,
orientation, size and number (needed for direction 5, "outward", which is a progression).

For continuous values (size, angles) pass a tolerance-aware comparison through `same`, e.g.
`same={"size": lambda a, b: abs(a - b) <= 3}`. The default is exact ==. For direction 5, features whose
values don't order with < (e.g. rotations that wrap around) can pass `progression={feature: f}` with
f(level_values_0_to_3, answer_value) -> (is_progression, answer_continues_it).

Checks per (item, feature), by the feature's role in that item:
  constant   (feature not in the code)  cells_consistent   all 8 cells equal
                                         answer_consistent  correct option equals them
  direction 1-4 (constant along lines)   within_line        cells on the same line equal
                                         between_lines      the 3 lines have 3 different values (Latin square)
                                         answer_consistent  correct option equals the blank's line value
  direction 5   (outward progression)    within_level       cells with equal row+col equal
                                         monotonic          levels 0..3 strictly increase or decrease
                                         answer_consistent  correct option continues past level 3

Item-level extractors (that use context from the whole item) can be passed as
`extract_item(cells, options) -> (8 cell dicts, 8 option dicts)` instead of `extract` (or
`extract_item(name, cells, options)`, e.g. to apply per-item hand corrections).

Usage:
    from validate_extraction import validate_extractor
    checks, summary = validate_extractor(my_extract)
    summary                                   # pass rate per feature x role x check
    checks[~checks.passed].head(20)           # failures with the values seen, to inspect by eye
"""
import inspect
import time

import pandas as pd

from items import CELL_POS, FEATURES, BLANK_POS, items_table, load_item, parse_structure

ORDERED = {"shading", "orientation", "size", "number"}

# which "line" a position belongs to, for directions 1-4 (diagonals wrap around the grid)
LINE_KEY = {
    1: lambda r, c: r,              # horizontal: same row
    2: lambda r, c: c,              # vertical: same column
    3: lambda r, c: (r + c) % 3,    # ↗ diagonal, wrapped
    4: lambda r, c: (r - c) % 3,    # ↘ diagonal, wrapped
}


def _eq(same, feature):
    return same.get(feature, lambda a, b: a == b)


def _all_same(values, eq):
    return all(eq(values[0], v) for v in values[1:])


def _check_feature(feature, role, cell_vals, answer_val, eq, progression=None):
    """Return a list of (check, passed, detail) for one feature in one item."""
    out = []
    if role == "constant":
        ok = _all_same(cell_vals, eq)
        out.append(("cells_consistent", ok, f"cells={cell_vals}"))
        out.append(("answer_consistent", ok and eq(cell_vals[0], answer_val),
                    f"cells={cell_vals[0] if ok else cell_vals} answer={answer_val}"))
        return out

    if role in (1, 2, 3, 4):
        key = LINE_KEY[role]
        lines = {}
        for (r, c), v in zip(CELL_POS, cell_vals):
            lines.setdefault(key(r, c), []).append(v)
        within = all(_all_same(vs, eq) for vs in lines.values())
        reps = [vs[0] for _, vs in sorted(lines.items())]
        between = within and all(not eq(reps[i], reps[j])
                                 for i in range(len(reps)) for j in range(i + 1, len(reps)))
        blank_line = lines[key(*BLANK_POS)]
        detail = f"lines={dict(sorted(lines.items()))}"
        out.append(("within_line", within, detail))
        out.append(("between_lines", between, detail))
        out.append(("answer_consistent", within and eq(blank_line[0], answer_val),
                    f"blank line={blank_line} answer={answer_val}"))
        return out

    # direction 5: progression over row + col (levels 0..3 visible, the blank is level 4)
    levels = {}
    for (r, c), v in zip(CELL_POS, cell_vals):
        levels.setdefault(r + c, []).append(v)
    within = all(_all_same(vs, eq) for vs in levels.values())
    reps = [levels[k][0] for k in range(4)]
    last = reps[-1]
    if progression is not None:          # feature-specific rule, e.g. rotation steps that wrap around
        mono, continues = progression(reps, answer_val)
        mono, continues = within and mono, within and mono and continues
    else:
        steps = list(zip(reps, reps[1:]))
        inc = all(a < b and not eq(a, b) for a, b in steps)
        dec = all(a > b and not eq(a, b) for a, b in steps)
        mono = within and (inc or dec)
        continues = mono and not eq(last, answer_val) and ((inc and answer_val > last) or (dec and answer_val < last))
    detail = f"levels={dict(sorted(levels.items()))}"
    out.append(("within_level", within, detail))
    out.append(("monotonic", mono, detail))
    out.append(("answer_consistent", continues, f"level3={last} answer={answer_val}"))
    return out


def validate_extractor(extract=None, same=None, names=None, verbose=True, progression=None, extract_item=None):
    """Run `extract` over every non-logic item (or `names`) and check it against the structure codes.

    Returns (checks, summary):
      checks  - one row per item x feature x check: name, group, structure, feature, role, check, passed, detail
      summary - pass rate and count per feature x role x check
    """
    same = same or {}
    progression = progression or {}
    df = items_table(["One Relation", "Two Relations", "Three Relations"])
    if names is not None:
        names = [names] if isinstance(names, str) else list(names)
        df = df[df["name"].isin(names)]

    rows, t0 = [], time.time()
    for k, item in enumerate(df.itertuples(index=False), 1):
        cells, options = load_item(item.name, gray_scale=True)
        roles = {FEATURES[f]: d for f, d in parse_structure(item.structure)}
        base = {"name": item.name, "group": item.group, "structure": item.structure}
        try:
            if extract_item is not None:      # item-level extractor: (cells, options) -> (8 dicts, 8 dicts)
                if "name" in inspect.signature(extract_item).parameters:   # e.g. overrides.describe_item_fixed
                    cf, of = extract_item(item.name, cells, options)
                else:
                    cf, of = extract_item(cells, options)
                cell_feats = [f or {} for f in cf]
                answer_feats = of[int(item.correct_answer) - 1] or {}
            else:
                cell_feats = [extract(c) or {} for c in cells]
                answer_feats = extract(options[int(item.correct_answer) - 1]) or {}
        except Exception as e:  # record and keep going, so one bad crop doesn't stop the run
            rows.append({**base, "feature": "*", "role": "-", "check": "extract_error",
                         "passed": False, "detail": f"{type(e).__name__}: {e}"})
            continue

        for feature in FEATURES.values():
            cell_vals = [f.get(feature) for f in cell_feats]
            answer_val = answer_feats.get(feature)
            if any(v is None for v in cell_vals) or answer_val is None:
                continue  # feature not implemented (or not returned) -> skipped
            role = roles.get(feature, "constant")
            if role == 5 and feature not in ORDERED:
                continue
            for check, passed, detail in _check_feature(feature, role, cell_vals, answer_val,
                                                        _eq(same, feature), progression.get(feature)):
                rows.append({**base, "feature": feature,
                             "role": role if role == "constant" else f"dir{role}",
                             "check": check, "passed": bool(passed), "detail": detail})
        if verbose and (k % 200 == 0 or k == len(df)):
            print(f"  {k}/{len(df)} items  ({time.time() - t0:.1f}s)")

    checks = pd.DataFrame(rows, columns=["name", "group", "structure", "feature", "role",
                                         "check", "passed", "detail"])
    if checks.empty:
        return checks, pd.DataFrame()
    summary = (checks.groupby(["feature", "role", "check"])["passed"]
                     .agg(pass_rate="mean", n="size")
                     .reset_index())
    summary["pass_rate"] = summary["pass_rate"].round(3)
    return checks, summary
