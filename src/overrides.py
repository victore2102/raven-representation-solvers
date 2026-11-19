"""Hand corrections to Solver A's automatic perception (Victor's decision: automatic + hand-fix a sample).

Corrections live in `annotations/extraction_overrides.csv` (Victor, by hand) and
`annotations/llm_overrides.csv` (LLM annotator, `scripts/llm_annotate.py`), one row per fixed value; when both
correct the same value, the human correction wins:

    name,crop,feature,value,note
    A4D5E3_2,c5,shape,tee,tiny T read as trapezoid

  crop     c0..c7 = matrix cells (row-major, same indices as load_item), o1..o8 = answer options (1-based,
           like correct_answer)
  feature  shape | orientation | size | shading | number
  value    shape:       a kind (ellipse, rectangle, triangle, tee, diamond, trapezoid) -> that kind in the
                        item's own width/height variant for it, or like:<crop> to copy another crop's shape
           orientation: degrees (0, 45, ..., 315), or like:<crop>
           size:        like:<crop> (same size as another crop), or a number (drawing scale)
           shading:     a gray level (255, 229, 178, 118, 64), or like:<crop>
           number:      an integer, or like:<crop>

    from overrides import describe_item_fixed, add_override
    cells_d, opts_d = describe_item_fixed("A4D5E3_2", cells, options)   # automatic + corrections
"""
import csv
from pathlib import Path

from extract_a import Orientation, SYMMETRIC_180, describe_item
from items import ROOT

OVERRIDES = ROOT / "annotations" / "extraction_overrides.csv"          # Victor's hand corrections
LLM_OVERRIDES = ROOT / "annotations" / "llm_overrides.csv"            # LLM annotator (scripts/llm_annotate.py)
FIELDS = ["name", "crop", "feature", "value", "note"]
FEATURES = ("shape", "orientation", "size", "shading", "number")


def load_overrides(path=OVERRIDES):
    """{item name: [(crop, feature, value), ...]} in file order."""
    out = {}
    if Path(path).exists():
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                out.setdefault(row["name"], []).append((row["crop"].strip(), row["feature"].strip(),
                                                        row["value"].strip()))
    return out


def add_override(name, crop, feature, value, note="", path=OVERRIDES):
    """Append one correction (creates the file with a header if needed)."""
    assert feature in FEATURES, f"feature must be one of {FEATURES}"
    assert crop[0] in "co" and crop[1:].isdigit(), "crop must look like c0..c7 or o1..o8"
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow({"name": name, "crop": crop, "feature": feature, "value": str(value), "note": note})


def _slot(crop, cells_d, opts_d):
    i = int(crop[1:])
    return cells_d[i] if crop[0] == "c" else opts_d[i - 1]


def _apply(d, feature, value, cells_d, opts_d):
    if value.startswith("like:"):
        d[feature] = _slot(value[5:], cells_d, opts_d)[feature]
        return
    if feature == "shape":
        # use the width/height this item already uses for that kind; otherwise keep the current variant
        known = [x["shape"] for x in cells_d + opts_d if x.get("shape") and x["shape"][0] == value]
        _, w, h = known[0] if known else d["shape"]
        d["shape"] = (value, w, h)
        if d.get("orientation") is not None:
            period = 180 if value in SYMMETRIC_180 and w != h else 360
            d["orientation"] = Orientation(d["orientation"].degrees % period, period, value)
    elif feature == "orientation":
        kind = d["shape"][0] if d.get("shape") else ""
        period = d["orientation"].period if d.get("orientation") else 360
        d["orientation"] = Orientation(int(value) % period, period, kind)
    elif feature == "size":
        d["size"] = float(value)
    else:
        d[feature] = int(value)


def all_overrides(use_llm=True):
    """Corrections from every source, merged per item: LLM first, then human, so a human correction of the
    same value always wins."""
    merged = {}
    sources = ([load_overrides(LLM_OVERRIDES)] if use_llm else []) + [load_overrides(OVERRIDES)]
    for src in sources:
        for name, rows in src.items():
            merged.setdefault(name, []).extend(rows)
    return merged


def describe_item_fixed(name, cells, options, overrides=None, use_llm=True):
    """Automatic perception (extract_a.describe_item) with this item's corrections applied
    (LLM annotations, then Victor's hand corrections, which take precedence)."""
    cells_d, opts_d = describe_item(cells, options)
    overrides = all_overrides(use_llm) if overrides is None else overrides
    for crop, feature, value in overrides.get(name, []):
        _apply(_slot(crop, cells_d, opts_d), feature, value, cells_d, opts_d)
    return cells_d, opts_d
