"""Item loading shared by every solver, script and notebook.

    from items import items_table, load_item, parse_structure

    df = items_table()                       # the cleaned 840-row table (data/items.csv)
    cells, options = load_item("A1_1")       # 8 matrix cells + 8 answer options, each 100x100

Cell order is row-major with the blank dropped: index k sits at CELL_POS[k] = (row, col), and the
blank is position (2, 2). Option list index i is answer option i + 1 (matches `correct_answer`).
"""
import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from crop_cells import split_image

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
ITEMS_CSV = ROOT / "data" / "items.csv"

GROUP_ORDER = ["One Relation", "Two Relations", "Three Relations", "Logic"]

# image geometry (verified on all 1,680 PNGs)
PROBLEM_SIZE = (308, 308)   # (rows, cols) in pixels
ANSWER_SIZE = (206, 410)

# (row, col) of each matrix cell in the order load_item returns them; the blank is (2, 2)
CELL_POS = [(r, c) for r in range(3) for c in range(3)][:8]
BLANK_POS = (2, 2)

# structure-code key (from the dataset legend)
FEATURES = {"A": "shape", "B": "shading", "C": "orientation", "D": "size", "E": "number"}
DIRECTIONS = {1: "horizontal", 2: "vertical", 3: "↗ diagonal", 4: "↘ diagonal",
              5: "outward from top-left"}
LOGIC = {"X": "OR", "Y": "AND", "Z": "XOR"}


@lru_cache(maxsize=None)
def _items_table():
    df = pd.read_csv(ITEMS_CSV)
    assert len(df) == 840, f"expected 840 items in {ITEMS_CSV}, got {len(df)}"
    assert df["name"].is_unique, "duplicate item names; re-run notebooks/00_data_sanity.ipynb"
    return df


def items_table(groups=None):
    """The cleaned item table (a fresh copy, safe to modify). Optionally filter to some groups."""
    df = _items_table().copy()
    if groups is not None:
        groups = [groups] if isinstance(groups, str) else list(groups)
        unknown = set(groups) - set(GROUP_ORDER)
        assert not unknown, f"unknown group(s): {unknown}"
        df = df[df["group"].isin(groups)].reset_index(drop=True)
    return df


@lru_cache(maxsize=None)
def _png_index():
    index = {p.stem: p for p in DATA_RAW.rglob("*.png")}
    assert len(index) == 1680, f"expected 1680 PNGs under {DATA_RAW}, got {len(index)}; run scripts/get_data.py"
    return index


def load_item(name, gray_scale=True):
    """Return (cells, options) for one item: two lists of eight 100x100 uint8 arrays."""
    pngs = _png_index()
    cells = split_image(pngs[name], *PROBLEM_SIZE, gray_scale=gray_scale, drop_blank=True)
    options = split_image(pngs[name + "_Answers"], *ANSWER_SIZE, gray_scale=gray_scale)
    assert len(cells) == 8 and len(options) == 8, f"{name}: expected 8 cells and 8 options"
    return cells, options


def parse_structure(code):
    """'A3B1C2' -> [('A', 3), ('B', 1), ('C', 2)]. Logic codes (X/Y/Z) return []."""
    code = str(code).strip()
    if code in LOGIC:
        return []
    return [(f, int(d)) for f, d in re.findall(r"([A-E])([1-5])", code)]


def decode_structure(code):
    """Plain-English version of a structure code, e.g. 'shape (horizontal) + shading (vertical)'."""
    code = str(code).strip()
    if code in LOGIC:
        return f"logic: {LOGIC[code]}"
    return " + ".join(f"{FEATURES[f]} ({DIRECTIONS[d]})" for f, d in parse_structure(code)) or code
