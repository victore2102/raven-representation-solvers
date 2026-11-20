"""Solver A's perception front end: turn each 100x100 cell into symbols.

Approach (Victor's decision, 2026-11-17): **template matching against the generator's own vocabulary.**
The Sandia generator (github.com/sandialabs/Matrices, `SandiaGeneratedMatrixTool-1.0.0-source`) draws
every object from a small fixed set:
  - 6 shape types (surface/*SGMSurfaceFeature.java): ellipse, rectangle, triangle, tee, diamond, trapezoid
  - width x height (SGMSurfaceFeatureGenerator): w, h in {0.25, 0.5, 0.75} of the cell, giving 6 variants
    (1:2, 1:3, 2:3 and their swaps)
  - rotation in 45 degree steps (ApplyRotationSGMStructureFeature)
  - scale in x0.66 steps (ApplyScalingSGMStructureFeature)
  - fill: white, grey75, grey40, grey10, black (fillpattern/*), rendered over white as gray levels
    255, 229, 178, 118, 64 (we measured exactly these)
  - number: copies of one object on a 2x2 or 3x3 grid (TranslationalNumerositySGMStructureFeature)

Each object (outer contour) is normalized for position and scale and compared with every
(type, variant, rotation) template by overlap (IoU). The best template gives shape and orientation; the
object's area relative to that template's unit area gives its scale (size), comparable across shapes.

Cognitive framing (for the report): Solver A is given the shape vocabulary in advance, the way a person
already has the concepts "triangle" or "T" before the task. It is still a hand-supplied representation in
Chalmers et al.'s (1992) sense, but built automatically from pixels and validated, not typed in.

    from extract_a import describe_cell
    describe_cell(cell)   # -> {"shape": ..., "shading": ..., "orientation": ..., "size": ..., "number": ...}

Value types (what Solver A and the validator compare):
  shape        ("triangle", 0.25, 0.75)  type + width/height variant (unordered for symmetric types)
  orientation  Orientation(degrees, period)  equality respects symmetry (see `same_orientation`)
  size         float scale (1.0 = base size; x0.66 per step), compare with tolerance (`same_size`)
  shading      int gray level, snapped to the palette (lower = darker)
  number       int count of objects
"""
from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np

CELL = 100                       # cell size in pixels
CANVAS = 128                     # normalization canvas for matching
TARGET_AREA = 1200.0             # every mask is scaled to this area before matching
ROTATIONS = list(range(0, 360, 45))
FILL_PALETTE = np.array([255, 229, 211, 178, 118, 64])   # 211 occurs in the data but not in the 5 fills
INK = 250                        # gray < INK counts as ink

# width/height variants from SGMSurfaceFeatureGenerator (fractions of the cell), plus 1:1 (circles,
# squares, 1:1 triangles/Ts occur in the norming set although the released source never produces them;
# measured sizes show both 0.5 x 0.5 and 0.75 x 0.75; describe_item resolves which from context)
VARIANTS = [(0.25, 0.5), (0.5, 0.25), (0.25, 0.75), (0.75, 0.25), (0.5, 0.75), (0.75, 0.5), (0.75, 0.75), (0.5, 0.5)]
SYMMETRIC_180 = {"ellipse", "rectangle"}     # look identical after a 180 degree turn


# ----------------------------------------------------------------------------------------------
# Templates (paths copied from surface/*SGMSurfaceFeature.java; image y axis points down)
# ----------------------------------------------------------------------------------------------

def _outline(kind, w, h):
    hw, hh = w / 2, h / 2
    if kind == "rectangle":
        return [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    if kind == "triangle":
        return [(-hw, hh), (hw, hh), (0, -hh)]
    if kind == "diamond":
        return [(-hw, -hh / 2), (0, hh), (hw, -hh / 2), (0, -hh)]
    if kind == "trapezoid":
        return [(-hw, hh), (hw, hh), (w / 4, -hh), (-w / 4, -hh)]
    if kind == "tee":
        qw, qh = w / 4, h / 4
        return [(-hw, -hh), (hw, -hh), (hw, -qh), (qw, -qh), (qw, hh), (-qw, hh), (-qw, -qh), (-hw, -qh)]
    if kind == "ellipse":
        t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
        return list(zip(hw * np.cos(t), hh * np.sin(t)))
    raise ValueError(kind)


KINDS = ["ellipse", "rectangle", "triangle", "tee", "diamond", "trapezoid"]


def _poly_area(pts):
    x, y = np.array(pts).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


def _normalize(mask):
    """Scale a binary mask to TARGET_AREA and center it (by centroid) on a CANVAS x CANVAS grid."""
    ys, xs = np.nonzero(mask)
    area = len(xs)
    f = np.sqrt(TARGET_AREA / area)
    cy, cx = ys.mean(), xs.mean()
    M = np.float32([[f, 0, CANVAS / 2 - f * cx], [0, f, CANVAS / 2 - f * cy]])
    out = cv2.warpAffine(mask.astype(np.float32), M, (CANVAS, CANVAS), flags=cv2.INTER_LINEAR)
    return out > 0.5


@lru_cache(maxsize=1)
def _templates():
    """All (kind, w, h, rotation) templates, normalized.

    Returns (labels, stack[N, CANVAS, CANVAS], unit_areas, solidity) where solidity = area / convex-hull
    area (a T is clearly non-convex, a trapezoid is convex)."""
    labels, masks, unit_areas, solidity = [], [], [], []
    # rotation is the OUTER loop so that, when two templates are pixel-identical (a wide rectangle at 0
    # degrees vs a tall one at 90), the unrotated reading comes first and wins the tie
    for rot in ROTATIONS:
        for kind in KINDS:
            for w, h in VARIANTS:
                if kind in SYMMETRIC_180 and rot >= 180:
                    continue
                if kind in SYMMETRIC_180 and w == h and rot >= 90:     # squares/circles: 90 deg symmetry
                    continue
                pts = np.array(_outline(kind, w * CELL, h * CELL))
                t = np.deg2rad(rot)
                R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                p = pts @ R.T * 4 + 2 * CANVAS                 # draw big for accuracy, then normalize
                m = np.zeros((4 * CANVAS, 4 * CANVAS), np.uint8)
                cv2.fillPoly(m, [np.round(p).astype(np.int32)], 1)
                labels.append((kind, w, h, rot))
                masks.append(_normalize(m))
                unit_areas.append(_poly_area(pts))
                solidity.append(_poly_area(pts) / cv2.contourArea(cv2.convexHull(pts.astype(np.float32))))
    return labels, np.stack(masks), np.array(unit_areas), np.array(solidity)


# ----------------------------------------------------------------------------------------------
# Objects
# ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Orientation:
    degrees: int
    period: int          # 360 asymmetric, 180 half-turn symmetric, 90 square, 1 circle
    kind: str = ""

    def __repr__(self):
        return f"{self.degrees}deg/{self.period}"


def same_orientation(a, b):
    """Equal up to the symmetry of the shapes involved (a 180 degree turn is invisible on a rectangle).

    Across DIFFERENT shape types, a half-turn-symmetric shape (ellipse, rectangle) is compared modulo 90:
    a wide rectangle at 0 degrees and a tall one at 90 are the same picture, so its rotation relative to,
    say, a triangle is genuinely ambiguous in the stimulus."""
    period = min(a.period, b.period)
    if a.kind != b.kind and period == 180:
        period = 90
    return (a.degrees - b.degrees) % period == 0


def same_size(a, b, tol=0.20):
    """Sizes differ by x0.66 per step (52% apart going up), so a 20% tolerance separates steps while
    absorbing the ~15% measurement noise on very small objects."""
    return abs(np.log(a / b)) < np.log(1 + tol)


def _segment(cell):
    """Outer contours of ink, each as a filled mask (handles white-filled shapes)."""
    ink = (cell < INK).astype(np.uint8)
    contours, _ = cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        m = np.zeros_like(ink)
        cv2.drawContours(m, [c], -1, 1, -1)
        if m.sum() >= 8:            # ignore specks
            out.append(m.astype(bool))
    return out


def _fill_level(cell, mask):
    """Median gray inside the object, snapped to the palette.

    The outline is pure black (0) and the images have no anti-aliasing, so outline pixels are dropped by
    value (gray <= 8) rather than by eroding the mask, which removes the whole interior of tiny shapes and
    made small white shapes read as black. (The darkest fill seen, gray 16, is kept.)"""
    vals = cell[mask]
    fill = vals[vals > 8]
    if len(fill) == 0:
        return int(FILL_PALETTE[-1])            # all outline: treat as the darkest fill
    g = float(np.median(fill))
    return int(FILL_PALETTE[np.argmin(np.abs(FILL_PALETTE - g))])


def _solidity(mask):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=cv2.contourArea)
    hull = cv2.contourArea(cv2.convexHull(c))
    return mask.sum() / hull if hull else 1.0


SOLIDITY_WEIGHT = 0.5


TOP_K = 24                     # candidates re-scored at native resolution
NATIVE_SCALES = np.linspace(0.85, 1.15, 7)


@lru_cache(maxsize=None)
def _unit_points(kind, w, h, rot):
    pts = np.array(_outline(kind, w * CELL, h * CELL), dtype=np.float64)
    t = np.deg2rad(rot)
    R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return pts @ R.T


def _native_iou(mask, label, return_scale=False):
    """Redraw one template at the object's own pixel size (filled, with a 1 px outline as the generator
    draws it) and compare at native resolution. Small objects are dominated by their outline, which the
    normalized comparison exaggerates; drawing at true size removes that distortion."""
    kind, w, h, rot = label
    ys, xs = np.nonzero(mask)
    cy, cx = ys.mean(), xs.mean()
    pts = _unit_points(kind, w, h, rot)
    s0 = np.sqrt(mask.sum() / max(_poly_area(pts), 1e-6))
    pad = 6
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
    obj = mask[y0:y1, x0:x1]
    best, best_scale = 0.0, s0
    for f in NATIVE_SCALES:
        p = pts * s0 * f
        p = p - p.mean(axis=0) + [cx - x0, cy - y0]
        r = np.zeros(obj.shape, np.uint8)
        poly = [np.round(p * 8).astype(np.int32)]
        cv2.fillPoly(r, poly, 1, shift=3)
        cv2.polylines(r, poly, True, 1, 1, shift=3)
        rb = r.astype(bool)
        # re-centre on the rendered centroid (polygon vertex mean != area centroid)
        ry, rx = np.nonzero(rb)
        if len(rx) == 0:
            continue
        dy, dx = int(round(cy - y0 - ry.mean())), int(round(cx - x0 - rx.mean()))
        rb = np.roll(np.roll(rb, dy, axis=0), dx, axis=1)
        inter = np.logical_and(rb, obj).sum()
        iou = inter / np.logical_or(rb, obj).sum()
        if iou > best:
            best, best_scale = iou, s0 * f
    return (best, best_scale) if return_scale else best


def _ious(mask):
    """Match score of one object with every template.

    Stage 1 (all templates): overlap after normalizing position and scale, minus a convexity mismatch
    penalty (separates a T from a trapezoid when drawn small: the T's notches keep it non-convex).
    Stage 2 (top TOP_K): re-score by drawing the template at the object's native pixel size.
    Templates outside the top K keep their stage-1 score minus 1, so they rank below every re-scored one."""
    labels, stack, _, tsol = _templates()
    m = _normalize(mask)
    iou = np.logical_and(stack, m).sum(axis=(1, 2)) / np.logical_or(stack, m).sum(axis=(1, 2))
    score = iou - SOLIDITY_WEIGHT * np.abs(tsol - _solidity(mask))
    out = score - 1.0
    for i in np.argsort(score)[-TOP_K:]:
        out[i] = _native_iou(mask, labels[i])
    return out


def describe_object(cell, mask, iou=None, allowed=None):
    """Best-matching template for one object, plus fill and scale.

    allowed: optional set of (kind, w, h) shapes to choose among (the item's shape vocabulary).
    """
    labels, stack, unit_areas, _ = _templates()
    iou = _ious(mask) if iou is None else iou
    if allowed:
        keep = np.array([(l[0], l[1], l[2]) in allowed for l in labels])
        i = int(np.argmax(np.where(keep, iou, -1)))
    else:
        i = int(np.argmax(iou))
    kind, w, h, rot = labels[i]
    if kind == "ellipse" and w == h:   # circle: orientation is meaningless
        shape, period, rot = (kind, w, h), 1, 0
    elif kind == "rectangle" and w == h:   # square
        shape, period = (kind, w, h), 90
    elif kind in SYMMETRIC_180:        # canonical form: w <= h (a swap is a 90 degree turn)
        if w > h:
            w, h, rot = h, w, (rot + 90) % 180
        shape, period = (kind, w, h), 180
    else:
        shape, period = (kind, w, h), 360
    # size = the drawing scale of the best native-resolution fit (outline excluded), so small objects are
    # not inflated by their 1 px outline
    scale = float(_native_iou(mask, labels[i], return_scale=True)[1])
    return {"shape": shape, "orientation": Orientation(rot, period, kind), "size": scale,
            "shading": _fill_level(cell, mask), "iou": float(iou[i]), "area": int(mask.sum())}


def describe_cell(cell, detail=False):
    """Symbols for one cell. All objects in a Sandia cell are copies, so the largest one describes it.

    number = objects counted, correcting for copies that touch and merge into one outline
    (a merged blob counts as round(area / single-object area)).
    """
    masks = _segment(cell)
    if not masks:
        return {"shape": None, "orientation": None, "size": None, "shading": None, "number": 0}
    objs = [describe_object(cell, m) for m in masks]
    single = min(o["area"] for o in objs)
    number = int(sum(max(1, round(o["area"] / single)) for o in objs))
    main = max(objs, key=lambda o: o["iou"] if o["area"] < 1.6 * single else -1)  # a clean single copy
    out = {"shape": main["shape"], "orientation": main["orientation"], "size": main["size"],
           "shading": main["shading"], "number": number}
    if detail:
        out["objects"] = objs
    return out


def orientation_progression(levels, answer):
    """Rotation progressing in equal steps (mod the shape's symmetry), e.g. 0, 45, 90, 135 -> 180."""
    period = min(o.period for o in levels + [answer])
    if period <= 1:
        return False, False
    diffs = [(b.degrees - a.degrees) % period for a, b in zip(levels, levels[1:])]
    step = diffs[0]
    is_prog = step != 0 and all(d == step for d in diffs)
    return is_prog, is_prog and (answer.degrees - levels[-1].degrees) % period == step


def _pool_copies(masks, ivs):
    """Every copy in a Sandia cell is the same object, so pool the template evidence over the copies
    (objects of similar area; merged blobs of touching copies are excluded from the pool) and give each
    copy the pooled scores. Tiny copies are individually ambiguous; together they are much less so."""
    if len(masks) < 2:
        return ivs
    areas = np.array([m.sum() for m in masks], dtype=float)
    single = np.median(areas)
    copies = [i for i, a in enumerate(areas) if 0.6 * single <= a <= 1.6 * single]
    if len(copies) < 2:
        return ivs
    pooled = np.mean([ivs[i] for i in copies], axis=0)
    return [pooled if i in copies else iv for i, iv in enumerate(ivs)]


def _best_per_shape(iv):
    """For one object's template scores, the best score per (kind, w, h) over rotations."""
    labels = _templates()[0]
    best = {}
    for (kind, w, h, _), s in zip(labels, iv):
        k = (kind, w, h)
        if s > best.get(k, -9):
            best[k] = s
    return best


def describe_item(cells, options, vocab_margin=0.08, cell_margin=0.08, min_conf_area=400, detail=False):
    """Item-level perception: describe all 8 cells and 8 options in the context of the whole item.

    The generator gives each shape TYPE a single width/height variant within an item, so perception picks:
    1. Kinds: the shape types present in the matrix (best match of each clear object, area >=
       min_conf_area px; if there are none, an area-weighted vote over all matrix objects).
    2. One variant per kind: the width/height variant with the best total fit over the matrix objects
       of that kind. For 1:1 shapes, two variants (0.5 and 0.75 of the cell) are pixel-identical up to
       scale (their ratio, 1.5, is one size step). Choose the one that makes this kind's size agree with
       the other kinds in the item (the simplest description); if it is the only kind, use 0.75.
    3. Each object is read as its kind in that variant (best rotation), unless a shape outside the
       vocabulary fits clearly better: by > cell_margin for matrix cells (they define the vocabulary, so
       leaving it needs strong evidence) and by > vocab_margin for answer options (which may contain novel
       distractor shapes).
    Returns (cell_descriptions[8], option_descriptions[8]).
    """
    labels = _templates()[0]
    crops = list(cells) + list(options)
    segs = [_segment(c) for c in crops]
    ious = [_pool_copies(ms, [_ious(m) for m in ms]) for ms in segs]
    best = [[_best_per_shape(iv) for iv in ivs] for ivs in ious]

    # 1. kinds in the matrix
    votes = {}
    for ms, ivs in zip(segs[:8], ious[:8]):
        for m, iv in zip(ms, ivs):
            if m.sum() >= min_conf_area:
                k = labels[int(np.argmax(iv))][0]
                votes[k] = votes.get(k, 0) + 1
    if not votes:                                  # small objects only: bigger copies count more
        for ms, ivs in zip(segs[:8], ious[:8]):
            for m, iv in zip(ms, ivs):
                k = labels[int(np.argmax(iv))][0]
                votes[k] = votes.get(k, 0) + float(m.sum()) ** 2
        top = max(votes.values())
        votes = {k: v for k, v in votes.items() if v >= 0.25 * top}
    kinds = set(votes)

    # assign matrix objects to kinds, then 2. pick one variant per kind
    def kind_of(b):
        return max(kinds, key=lambda k: max(v for (kk, _, _), v in b.items() if kk == k))

    members = {k: [] for k in kinds}
    for ms, bs in zip(segs[:8], best[:8]):
        for m, b in zip(ms, bs):
            members[kind_of(b)].append((m, b))
    variant = {}
    for k, objs in members.items():
        if not objs:
            continue
        totals = {}
        for _, b in objs:
            for (kk, w, h), v in b.items():
                if kk == k:
                    totals[(w, h)] = totals.get((w, h), 0) + v
        variant[k] = max(totals, key=totals.get)

    unit = {(l[0], l[1], l[2]): a for l, a in zip(labels, _templates()[2])}

    def scales(k, wh, objs):
        return [np.sqrt(m.sum() / unit[(k, *wh)]) for m, _ in objs]

    # sizes of the non-1:1 kinds define the item's size levels; a 1:1 kind takes whichever reading puts
    # its objects on those levels (sizes may vary across the matrix, so compare to the nearest level)
    levels = [x for k in variant if variant[k][0] != variant[k][1] for x in scales(k, variant[k], members[k])]
    for k in variant:
        if variant[k][0] == variant[k][1]:                     # 1:1 shape: resolve 0.5 vs 0.75
            if levels:
                def misfit(wh):
                    return sum(min(abs(np.log(x / L)) for L in levels) for x in scales(k, wh, members[k]))
                variant[k] = min([(0.5, 0.5), (0.75, 0.75)], key=misfit)
            else:
                variant[k] = (0.75, 0.75)
    vocab = {(k, *wh) for k, wh in variant.items()}

    # 3. read every object
    out = []
    for idx, (crop, ms, ivs) in enumerate(zip(crops, segs, ious)):
        if not ms:
            out.append({"shape": None, "orientation": None, "size": None, "shading": None, "number": 0})
            continue
        margin = cell_margin if idx < 8 else vocab_margin
        objs = []
        for m, iv in zip(ms, ivs):
            in_vocab = describe_object(crop, m, iv, allowed=vocab)
            free = describe_object(crop, m, iv)
            objs.append(free if free["iou"] > in_vocab["iou"] + margin else in_vocab)
        out.append(_summarize(objs, detail))
    return out[:8], out[8:]


def _summarize(objs, detail=False):
    single = min(o["area"] for o in objs)
    number = int(sum(max(1, round(o["area"] / single)) for o in objs))
    main = max(objs, key=lambda o: o["iou"] if o["area"] < 1.6 * single else -1)
    out = {"shape": main["shape"], "orientation": main["orientation"], "size": main["size"],
           "shading": main["shading"], "number": number}
    if detail:
        out["objects"] = objs
    return out


# comparison functions for validate_extraction.validate_extractor(same=..., progression=...)
SAME = {"orientation": same_orientation, "size": same_size}
PROGRESSION = {"orientation": orientation_progression}
