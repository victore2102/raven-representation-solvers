"""Run Solver A on all 840 items and save results.

    python scripts/run_solver_a.py

  solver_a                    PRIMARY: perception = automatic + hand corrections (annotations/extraction_overrides.csv)
  solver_a_auto               perception = automatic only (no corrections)
  solver_a_order_reversed     robustness: hypothesis order constant, outward, ↘, ↗, columns, rows
  solver_a_order_diag_first   robustness: hypothesis order constant, ↗, ↘, outward, rows, columns
Takes ~3 min per run (~12 min total). Run one: python scripts/run_solver_a.py solver_a

Evaluate with: python src/scorer.py solver_a   (difficulty signal: see scripts/evaluate_solver_a.py)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness import run_solver, save_results  # noqa: E402
from solver_a import make_solver_a  # noqa: E402

RUNS = {
    "solver_a": dict(corrected=True),                      # PRIMARY: automatic + hand corrections
    "solver_a_auto": dict(corrected=False),                # automatic perception only
    # search-order robustness check (perception corrected; only the hypothesis order changes)
    "solver_a_order_reversed": dict(corrected=True, order=["constant", "outward", "diag_se", "diag_ne", "columns", "rows"]),
    "solver_a_order_diag_first": dict(corrected=True, order=["constant", "diag_ne", "diag_se", "outward", "rows", "columns"]),
}
only = sys.argv[1:]          # optionally: python scripts/run_solver_a.py solver_a
for name, kwargs in RUNS.items():
    if only and name not in only:
        continue
    print(f"running {name} {kwargs}")
    print("  saved", save_results(run_solver(make_solver_a(**kwargs)), name))
