"""Run the trivial baselines end to end and save results/baseline_random.csv, results/baseline_neighbor.csv.

    python scripts/run_baselines.py

The printed overall hit rate is only a smoke test of the plumbing (random should be near 12.5%).
Accuracy by group and the fit to the human profile come from src/scorer.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from baselines import neighbor_solver, random_solver  # noqa: E402
from harness import SCORE_COLS, run_solver, save_results  # noqa: E402

for name, solver in [("baseline_random", random_solver(seed=6795)),
                     ("baseline_neighbor", neighbor_solver)]:
    print(f"running {name}")
    res = run_solver(solver)
    path = save_results(res, name)
    picked = res[SCORE_COLS].to_numpy().argmax(axis=1) + 1
    print(f"  saved {path.relative_to(path.parents[1])}  |  smoke test: "
          f"{(picked == res['correct_answer']).mean():.1%} of items picked correctly overall\n")
