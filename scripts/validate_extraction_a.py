"""Validate Solver A's perception (automatic + any hand corrections) on all 780 non-logic items.

    python scripts/validate_extraction_a.py

Writes results/extraction_checks.csv (one row per item x feature x check) and prints pass rates.
Takes ~3 minutes.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extract_a import PROGRESSION, SAME  # noqa: E402
from harness import RESULTS_DIR  # noqa: E402
from overrides import describe_item_fixed, load_overrides  # noqa: E402
from validate_extraction import validate_extractor  # noqa: E402

checks, summary = validate_extractor(extract_item=describe_item_fixed, same=SAME, progression=PROGRESSION)
RESULTS_DIR.mkdir(exist_ok=True)
checks.to_csv(RESULTS_DIR / "extraction_checks.csv", index=False)

ok = checks.groupby(["group", "name"]).passed.all()
print(f"\nhand-corrected items: {len(load_overrides())}")
print(f"items passing every check: {ok.mean():.1%} ({ok.sum()}/{len(ok)})")
print(ok.groupby("group").agg(["mean", "sum", "size"]).round(3))
print("\nper feature (share of items where the feature passes all its checks):")
print(checks.groupby(["name", "feature"]).passed.all().groupby("feature").mean().round(3).to_string())
