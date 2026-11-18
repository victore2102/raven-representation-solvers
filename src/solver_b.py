"""Solver B: iconic (imagery) representation.

Implements the "affine model" of Kunda, McGreggor & Goel (2013), "A computational model for solving
problems from the Raven's Progressive Matrices intelligence test using iconic visual representations",
Cognitive Systems Research 22-23, 47-66. Section numbers below refer to that paper.

The representation is the picture itself: each cell is a 100x100 array of ink values (no symbols, no
features). Reasoning is done with picture edits (rotations, reflections, overlays) and picture similarity.

Per item (Sec. 2.1):
  1. Induce: for every candidate edit and every complete row/column pair, measure how well the edit
     turns one picture into the next ("fitness" = similarity, 0..1).
  2. Predict: apply the best-fitting edit to the incomplete row/column to draw the missing picture.
  3. Choose: score each of the 8 options by its similarity to the drawn prediction.

    from solver_b import make_solver_b
    solve = make_solver_b()                    # Tversky similarity, "standard" configuration
    run_solver(solve)                          # see harness.py

Implementation notes / interpretations (flag these in the report's methods):
- Ink = 1 - gray/255, so background = 0, black = 1, gray fills = partial ink. The paper defines set
  operations as max/min/differences of grayscale intensities; on ink values, union = max,
  intersection = min, which is the same operation with black-on-white images.
- The 8 unary transforms match the paper's Fig. 6 and the 5 binary transforms match Fig. 7 (union = max,
  intersection = min, subtraction A-B, back-subtraction B-A, xor = max - min); checked against the figures.
  Subtractions are clipped at 0 (negative ink has no meaning).
- Composition rule (Table 1): if no ink differs, no composition; else if fewer pixels are removed than
  added, "addition" of X = B - t(A); otherwise "subtraction" of X = t(A) - B. (The table's first condition
  reads R(A-B) = 0; we read it as "no difference at all", since otherwise pure additions are never stored.)
- Unary edits are induced between adjacent entries (A->B, B->C) and applied to the last given entry of the
  incomplete row/column; binary edits use the first two entries to predict the third (Sec. 2.1, Fig. 5).
- Translation search (Table 1, step II) is optional (`max_shift`). The paper needed it for scanned,
  hand-aligned images; ours are pixel-aligned (verified in Phase 1), so the default is 0 (off).
- The paper also set any pixel with ink < 0.5 to 0 to remove scanner noise (p. 57). Not applied here
  (decision, Victor): our images are clean, and the threshold would erase light-gray fills (shading).
- Ties in fitness are broken by a fixed order: unary before binary, rows before columns (before
  diagonals), identity first.

EXTENSION (Victor's decision, 2026-11-17): `diagonals=True` adds the two wrapped diagonals as relation
directions, the fix Kunda et al. themselves propose for their Set D failures (Sec. 4.1, p. 58). Everything
else is unchanged, so the faithful model (diagonals=False) and the extension differ only in which cells
are related. Outward progressions (direction 5) are not added.

Report configuration (Victor's decision): "aggregate" is the primary Solver B; "standard" and "ssd" are
robustness checks. Both faithful and diagonal versions are reported.
"""
import numpy as np

# ----------------------------------------------------------------------------------------------
# Representation
# ----------------------------------------------------------------------------------------------

def to_ink(cell):
    """Grayscale uint8 crop -> float ink map in [0, 1] (0 = white background, 1 = black)."""
    return 1.0 - cell.astype(np.float32) / 255.0


# ----------------------------------------------------------------------------------------------
# Similarity (Sec. 2.4 and 2.6)
# ----------------------------------------------------------------------------------------------

def tversky(a, b):
    """Eq. (2): f(A ∩ B) / f(A ∪ B), with pixels as features, ∩ = min, ∪ = max, f = sum."""
    union = np.maximum(a, b).sum()
    if union == 0:
        return 1.0  # two blank pictures are identical
    return float(np.minimum(a, b).sum() / union)


def ssd(a, b):
    """Eq. (3): 1 / (1 + sum of squared differences). On our 0-1 ink scale (the paper used raw intensities)."""
    return 1.0 / (1.0 + float(((a - b) ** 2).sum()))


SIMILARITIES = {"tversky": tversky, "ssd": ssd}

# ----------------------------------------------------------------------------------------------
# Base transforms (Sec. 2.3)
# ----------------------------------------------------------------------------------------------

# the 8 rectilinear rotations and reflections (Fig. 6)
UNARY = {
    "identity": lambda a: a,
    "rot90": lambda a: np.rot90(a, 1),
    "rot180": lambda a: np.rot90(a, 2),
    "rot270": lambda a: np.rot90(a, 3),
    "flip_h": np.fliplr,
    "flip_v": np.flipud,
    "flip_diag": lambda a: a.T,
    "flip_antidiag": lambda a: np.rot90(a, 2).T,
}

# set operations on two pictures (Fig. 7), on ink values
BINARY = {
    "union": np.maximum,
    "intersection": np.minimum,
    "a_minus_b": lambda a, b: np.clip(a - b, 0, 1),
    "b_minus_a": lambda a, b: np.clip(b - a, 0, 1),
    "xor": lambda a, b: np.abs(a - b),
}


def shift(a, dx, dy):
    """Translate a picture by (dx, dy) pixels, filling with blank (zero ink)."""
    if dx == 0 and dy == 0:
        return a
    out = np.zeros_like(a)
    h, w = a.shape
    ys, yd = (slice(0, h - dy), slice(dy, h)) if dy >= 0 else (slice(-dy, h), slice(0, h + dy))
    xs, xd = (slice(0, w - dx), slice(dx, w)) if dx >= 0 else (slice(-dx, w), slice(0, w + dx))
    out[yd, xd] = a[ys, xs]
    return out


# ----------------------------------------------------------------------------------------------
# Inducing and applying one composite transformation (Table 1)
# ----------------------------------------------------------------------------------------------

def _best_shift(ta, b, sim, max_shift):
    """Step II: translation (dx, dy) of t(A) that best matches B, and that similarity."""
    best = (sim(ta, b), 0, 0)
    for dy in range(-max_shift, max_shift + 1):
        for dx in range(-max_shift, max_shift + 1):
            if dx or dy:
                s = sim(shift(ta, dx, dy), b)
                if s > best[0]:
                    best = (s, dx, dy)
    return best


def _composition(ta_shifted, b):
    """Step III: the leftover pixel difference stored as an addition or a subtraction."""
    removed = np.clip(ta_shifted - b, 0, 1)   # ink in t(A) but not in B
    added = np.clip(b - ta_shifted, 0, 1)     # ink in B but not in t(A)
    r_removed, r_added = removed.sum(), added.sum()
    if r_removed == 0 and r_added == 0:
        return None, None
    if r_removed <= r_added:
        return "add", added
    return "subtract", removed


def _apply(t_name, dx, dy, comp, operand, z):
    out = shift(UNARY[t_name](z), dx, dy)
    if comp == "add":
        out = np.clip(out + operand, 0, 1)
    elif comp == "subtract":
        out = np.clip(out - operand, 0, 1)
    return out


# ----------------------------------------------------------------------------------------------
# Which entries are related (Sec. 2.1, Fig. 5): lines of the 3x3 grid
# ----------------------------------------------------------------------------------------------

# A "line" is an ordered triple of grid positions. For each direction: the complete lines (all three
# cells visible) are where edits are learned; the incomplete line ends in the blank (2, 2) and is where the
# learned edit is applied.
LINES = {
    # Kunda et al. (2013): rows and columns
    "row": {"complete": [[(0, 0), (0, 1), (0, 2)], [(1, 0), (1, 1), (1, 2)]],
            "incomplete": [(2, 0), (2, 1), (2, 2)]},
    "col": {"complete": [[(0, 0), (1, 0), (2, 0)], [(0, 1), (1, 1), (2, 1)]],
            "incomplete": [(0, 2), (1, 2), (2, 2)]},
    # EXTENSION (not in the paper): wrapped diagonals, the fix Kunda et al. suggest in Sec. 4.1 (p. 58),
    # "considering diagonal sets of matrix entries in addition to rows and columns".
    # ↘ diagonal: cells with equal (row - col) mod 3, stepping (+1, +1) with wrap-around
    "diag_se": {"complete": [[(1, 0), (2, 1), (0, 2)], [(2, 0), (0, 1), (1, 2)]],
                "incomplete": [(0, 0), (1, 1), (2, 2)]},
    # ↗ diagonal: cells with equal (row + col) mod 3, stepping (+1, -1) with wrap-around
    "diag_ne": {"complete": [[(0, 0), (1, 2), (2, 1)], [(0, 2), (1, 1), (2, 0)]],
                "incomplete": [(0, 1), (1, 0), (2, 2)]},
}
FAITHFUL_DIRECTIONS = ("row", "col")
DIAGONAL_DIRECTIONS = ("row", "col", "diag_se", "diag_ne")


def _relations(directions):
    """Each relation: (kind, direction, source positions, target position, positions to apply it to).

    Unary: adjacent pairs (A->B, B->C) in complete lines, applied to the last given entry of the incomplete
    line. Binary: first two entries -> third in complete lines, applied to the incomplete line's first two.
    All unary relations come before all binary ones (this order is also the tie-break order).
    """
    unary, binary = [], []
    for d in directions:
        inc = LINES[d]["incomplete"]
        for a, b, c in LINES[d]["complete"]:
            unary += [("unary", d, [a], b, [inc[1]]), ("unary", d, [b], c, [inc[1]])]
            binary.append(("binary", d, [a, b], c, [inc[0], inc[1]]))
    return unary + binary


def _candidates(grid, sim, max_shift, directions=FAITHFUL_DIRECTIONS):
    """Every (relation, binary op, base transform) with its fitness and the pieces needed to apply it."""
    out = []
    for kind, direction, srcs, tgt, apply_to in _relations(directions):
        b = grid[tgt]
        ops = [None] if kind == "unary" else list(BINARY)
        for op in ops:
            a = grid[srcs[0]] if op is None else BINARY[op](grid[srcs[0]], grid[srcs[1]])
            for t_name, t in UNARY.items():
                ta = t(a)
                fit, dx, dy = _best_shift(ta, b, sim, max_shift)
                out.append({"kind": kind, "direction": direction, "op": op, "transform": t_name,
                            "fitness": fit, "dx": dx, "dy": dy, "a": a, "b": b, "srcs": srcs,
                            "apply_to": apply_to})
    return out


def _predict(c, grid):
    """Apply the chosen candidate to the incomplete row/column to draw the missing picture."""
    comp, operand = _composition(shift(UNARY[c["transform"]](c["a"]), c["dx"], c["dy"]), c["b"])
    if c["op"] is None:
        z = grid[c["apply_to"][0]]
    else:
        z = BINARY[c["op"]](grid[c["apply_to"][0]], grid[c["apply_to"][1]])
    return _apply(c["transform"], c["dx"], c["dy"], comp, operand, z), comp


# ----------------------------------------------------------------------------------------------
# The solver
# ----------------------------------------------------------------------------------------------

def make_solver_b(similarity="tversky", config="standard", max_shift=0, diagonals=False):
    """Build a Solver B function for harness.run_solver.

    similarity: "tversky" (paper's standard) or "ssd"
    config:     "standard"  - the single best-fitting candidate across any line (Sec. 2.6)
                "aggregate" - pick the edit whose fitness, averaged over all complete lines of one
                              direction, is highest; then use its best single line
    max_shift:  translation search radius in pixels (0 = off)
    diagonals:  False = faithful to the paper (rows and columns only)
                True  = EXTENSION: also relate cells along the two wrapped diagonals
    """
    assert config in ("standard", "aggregate"), f"unknown config {config}"

    def solve(cells, options):
        out = explain(cells, options, similarity=similarity, config=config, max_shift=max_shift,
                      diagonals=diagonals)
        for k in ("prediction", "sources", "n_candidates"):
            out.pop(k)
        return out
    return solve


def explain(cells, options, similarity="tversky", config="standard", max_shift=0, diagonals=False):
    """Everything Solver B does on one item, including the drawn prediction (for inspection/figures).

    Returns the same dict as the solver (scores + what it chose) plus:
      prediction   - the drawn missing picture (100x100 ink map, 0 = white, 1 = black)
      sources      - grid positions the chosen edit was learned from, e.g. [(0, 0)] -> (0, 1)
      n_candidates - how many (relation, op, transform) candidates were scored
    """
    sim = SIMILARITIES[similarity]
    ink = [to_ink(c) for c in cells]
    grid = {pos: ink[k] for k, pos in enumerate([(r, c) for r in range(3) for c in range(3)][:8])}
    directions = DIAGONAL_DIRECTIONS if diagonals else FAITHFUL_DIRECTIONS
    cands = _candidates(grid, sim, max_shift, directions)

    if config == "standard":
        best = max(cands, key=lambda c: c["fitness"])  # max() keeps the first on ties
        chosen_fit = best["fitness"]
    else:
        groups = {}
        for c in cands:
            groups.setdefault((c["kind"], c["direction"], c["op"], c["transform"]), []).append(c)
        key = max(groups, key=lambda k: np.mean([c["fitness"] for c in groups[k]]))
        chosen_fit = float(np.mean([c["fitness"] for c in groups[key]]))
        best = max(groups[key], key=lambda c: c["fitness"])

    prediction, comp = _predict(best, grid)
    return {
        "scores": [sim(prediction, to_ink(o)) for o in options],
        "fitness": chosen_fit,                 # how well the chosen edit explained the matrix
        "kind": best["kind"],                  # unary / binary
        "direction": best["direction"],        # row / col (/ diag_se / diag_ne with diagonals=True)
        "op": best["op"] or "",                # set operation (binary only)
        "transform": best["transform"],        # rotation / reflection
        "composition": comp or "",             # add / subtract / none
        "prediction": prediction,
        "sources": best["srcs"],
        "n_candidates": len(cands),
    }
