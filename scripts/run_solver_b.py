"""Run Solver B configurations (Kunda et al., 2013, plus a diagonal extension); save results/solver_b_<name>.csv.

    python scripts/run_solver_b.py

Faithful to the paper (rows and columns only):
  solver_b_aggregate       Tversky similarity, edit averaged over rows/columns   <- PRIMARY Solver B
  solver_b_standard        Tversky similarity, single best-fit edit (the paper's main model)
  solver_b_ssd             sum-of-squared-differences similarity, single best-fit edit
Extension (adds the two wrapped diagonals; Kunda et al. 2013, p. 58):
  solver_b_aggregate_diag  PRIMARY extension
  solver_b_standard_diag

Evaluate with:
  python src/scorer.py solver_b_aggregate solver_b_aggregate_diag solver_b_standard solver_b_standard_diag solver_b_ssd
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harness import run_solver, save_results  # noqa: E402
from solver_b import make_solver_b  # noqa: E402

CONFIGS = {
    "solver_b_aggregate": dict(similarity="tversky", config="aggregate"),
    "solver_b_standard": dict(similarity="tversky", config="standard"),
    "solver_b_ssd": dict(similarity="ssd", config="standard"),
    "solver_b_aggregate_diag": dict(similarity="tversky", config="aggregate", diagonals=True),
    "solver_b_standard_diag": dict(similarity="tversky", config="standard", diagonals=True),
}

for name, kwargs in CONFIGS.items():
    print(f"running {name} {kwargs}")
    path = save_results(run_solver(make_solver_b(**kwargs)), name)
    print(f"  saved {path}\n")
