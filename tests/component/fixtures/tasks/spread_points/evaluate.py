"""Evaluator for the spread_points toy task.

Called by the job scheduler as:
    python evaluate.py --program_path <program.py> --results_dir <dir>
"""

import argparse
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from shinka.core import run_shinka_eval

NUM_POINTS = 12
TOLERANCE = 1e-9


def validate(points: Any) -> Tuple[bool, Optional[str]]:
    if not isinstance(points, np.ndarray):
        return False, f"expected a numpy array, got {type(points).__name__}"
    if points.shape != (NUM_POINTS, 2):
        return False, f"expected shape ({NUM_POINTS}, 2), got {points.shape}"
    if not np.all(np.isfinite(points)):
        return False, "coordinates must be finite"
    if np.any(points < -TOLERANCE) or np.any(points > 1 + TOLERANCE):
        return False, "coordinates must lie in [0, 1]"
    return True, None


def min_pairwise_distance(points: np.ndarray) -> float:
    diffs = points[:, None, :] - points[None, :, :]
    distances = np.sqrt((diffs ** 2).sum(axis=-1))
    distances[np.diag_indices(len(points))] = np.inf
    return float(distances.min())


def aggregate(results: List[np.ndarray]) -> Dict[str, Any]:
    # run_shinka_eval aggregates every run, invalid ones included: score them 0,
    # otherwise e.g. fewer points than required would score higher
    errors = [error for valid, error in map(validate, results) if not valid]
    if errors:
        return {
            "combined_score": 0.0,
            "public": {"min_distance": 0.0},
            "private": {},
            "text_feedback": f"The points are invalid ({errors[0]}), so the score is 0.",
        }
    scores = [min_pairwise_distance(points) for points in results]
    score = float(np.mean(scores))
    return {
        "combined_score": score,
        "public": {"min_distance": score},
        "private": {},
        "text_feedback": f"The minimum distance between two points is {score:.4f}.",
    }


def main(program_path: str, results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    metrics, correct, error = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_experiment",
        num_runs=2,
        get_experiment_kwargs=lambda run_index: {"seed": run_index},
        validate_fn=validate,
        aggregate_metrics_fn=aggregate,
    )
    print(f"correct={correct} error={error} combined_score={metrics.get('combined_score')}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program_path", type=str, required=True)
    parser.add_argument("--results_dir", type=str, required=True)
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
