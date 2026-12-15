"""Toy task: place points in the unit square so that they are as spread out as possible."""

# Everything the evolved code may use. The task message tells the model not to
# add imports: code outside the EVOLVE-BLOCK is not evolved, and libraries that
# aren't imported here may be missing from the evaluation environment.
import itertools
import math

import numpy as np
from scipy import optimize, spatial

NUM_POINTS = 12


# EVOLVE-BLOCK-START
def place_points(num_points: int, rng: np.random.Generator) -> np.ndarray:
    """Returns an array of shape (num_points, 2) with coordinates in [0, 1].

    The goal is to maximize the minimum distance between any two points.
    This baseline places the points uniformly at random.
    """
    return rng.uniform(0.0, 1.0, size=(num_points, 2))
# EVOLVE-BLOCK-END


def run_experiment(seed: int = 0) -> np.ndarray:
    """Entry point called by the evaluator."""
    rng = np.random.default_rng(seed)
    return np.asarray(place_points(NUM_POINTS, rng), dtype=float)
