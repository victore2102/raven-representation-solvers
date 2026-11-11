"""Trivial reference solvers. They anchor the evaluation: any real solver should beat them.

- random_solver:   random scores. Accuracy should land near chance (1/8 = 12.5%) in every group, and its
                   margin should carry no information about human difficulty (the null profile).
- neighbor_solver: picks the option most pixel-similar to cell 8 (the cell left of the blank, index 7).
                   Works whenever the blank simply repeats its left neighbour (e.g. horizontal relations);
                   a "copy the neighbour" heuristic with no reasoning at all.
"""
import numpy as np


def random_solver(seed=0):
    rng = np.random.default_rng(seed)

    def solve(cells, options):
        return rng.random(8)
    return solve


def neighbor_solver(cells, options):
    """Score = negative mean absolute pixel difference to cell 8 (index 7), on a 0-1 scale."""
    neighbor = cells[7].astype(np.float32) / 255.0
    return [-float(np.abs(opt.astype(np.float32) / 255.0 - neighbor).mean()) for opt in options]
