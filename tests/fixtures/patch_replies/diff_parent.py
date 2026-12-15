"""Toy task: place points in the unit square so that they are as spread out as possible."""

import numpy as np

NUM_POINTS = 12


# EVOLVE-BLOCK-START
def place_points(num_points: int, rng: np.random.Generator) -> np.ndarray:
    """Returns an array of shape (num_points, 2) with coordinates in [0, 1].

    The goal is to maximize the minimum distance between any two points.
    This baseline places the points uniformly at random.
    """
    def halton(n, d):
        x = np.zeros(n)
        for i in range(n):
            num = i + 1
            for j in range(d):
                x[i] += (num % (2**(j+1))) / (2**(j+1))
                num //= 2**(j+1)
        return x

    x = halton(num_points, 1)
    y = halton(num_points, 2)

    points = np.column_stack((x, y))
    points = points / np.max(points, axis=0)
    return points
# EVOLVE-BLOCK-END


def run_experiment(seed: int = 0) -> np.ndarray:
    """Entry point called by the evaluator."""
    rng = np.random.default_rng(seed)
    return np.asarray(place_points(NUM_POINTS, rng), dtype=float)
