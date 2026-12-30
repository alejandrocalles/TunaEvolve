"""Evaluator of the linear codes task.

The program's `run_codes()` returns a generator matrix and the weight
distribution of its code. It runs in a process of its own, stopped after
`run_timeout_seconds`, so the program can't change the evaluator nor run
forever. The evaluator checks the matrix, computes the weight distribution
itself and scores the code from it (see `objective.py`). A reported
distribution that differs from the computed one is recorded in the private
metrics, and never used.

Run on its own from the repository root:
`uv run python -m examples.linear_codes.evaluate --results_dir <dir>`.
"""

import argparse
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import galois
import numpy as np

from examples.linear_codes.objective import minimum_distance, softlex_score
from shinka.core import run_shinka_eval

LENGTH = 50
DIMENSION = 12
DISTANCE_CAP = 18
SCORE_BASE = 2**DIMENSION
RUN_TIMEOUT_SECONDS = 300


def weight_distribution(generator: np.ndarray) -> np.ndarray:
    """A_0, ..., A_n: the number of codewords of each weight."""
    dimension, length = generator.shape
    messages = (np.arange(2**dimension)[:, None] >> np.arange(dimension)) & 1
    weights = (messages @ generator.astype(np.int64) % 2).sum(axis=1)
    return np.bincount(weights, minlength=length + 1)


def generator_matrix_error(generator: Any) -> Optional[str]:
    """Why `generator` isn't a valid generator matrix of the task, or `None`."""
    if not isinstance(generator, np.ndarray):
        return f"it must be a numpy array, got {type(generator).__name__}"
    if generator.dtype != np.bool_ and not np.issubdtype(generator.dtype, np.integer):
        return f"its entries must be integers, got dtype {generator.dtype}"
    if generator.shape != (DIMENSION, LENGTH):
        return f"its shape must be ({DIMENSION}, {LENGTH}), got {generator.shape}"
    if not np.isin(generator, (0, 1)).all():
        return "its entries must be 0 or 1"
    rank = np.linalg.matrix_rank(galois.GF(2)(np.asarray(generator, dtype=np.uint8)))
    if rank != DIMENSION:
        return f"its rank over GF(2) must be {DIMENSION}, got {rank}"
    return None


def validate(run_output: Any) -> Tuple[bool, Optional[str]]:
    if not isinstance(run_output, tuple) or len(run_output) != 2:
        return False, "run_codes() must return a tuple (generator matrix, weight distribution)"
    error = generator_matrix_error(run_output[0])
    if error is not None:
        return False, f"Invalid generator matrix: {error}"
    return True, None


def same_distribution(reported: Any, computed: np.ndarray) -> bool:
    try:
        reported = np.asarray(reported, dtype=np.int64)
    except (TypeError, ValueError, OverflowError):
        return False
    return reported.shape == computed.shape and np.array_equal(reported, computed)


def aggregate(results: List[Any], results_dir: str) -> Dict[str, Any]:
    run_output = results[0]
    if not validate(run_output)[0]:
        # run_shinka_eval reports the validation error, and the program gets no score
        return {"combined_score": None}
    generator = np.array(run_output[0].view(np.ndarray), dtype=np.uint8)
    distribution = weight_distribution(generator)
    distance = minimum_distance(distribution)
    reported_matches = same_distribution(run_output[1], distribution)
    if not reported_matches:
        print("The weight distribution reported by the program differs from the computed one.")
    np.savez(Path(results_dir) / "extra.npz", generator_matrix=generator, weight_distribution=distribution)
    return {
        "combined_score": softlex_score(distribution, DISTANCE_CAP, SCORE_BASE),
        "public": {
            "minimum_distance": distance,
            "minimum_weight_codewords": int(distribution[distance]),
        },
        "private": {
            "weight_distribution": distribution.tolist(),
            "reported_weight_distribution_matches": reported_matches,
        },
    }


def main(program_path: str, results_dir: str, run_timeout_seconds: float = RUN_TIMEOUT_SECONDS) -> None:
    os.makedirs(results_dir, exist_ok=True)
    metrics, correct, error = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_codes",
        num_runs=1,
        get_experiment_kwargs=lambda _: {},
        validate_fn=validate,
        aggregate_metrics_fn=lambda results: aggregate(results, results_dir),
        run_timeout_seconds=run_timeout_seconds,
    )
    print(f"Correct: {correct}" + (f" ({error})" if error else ""))
    print(f"Metrics: {metrics}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluates a program of the linear codes task")
    parser.add_argument("--program_path", default=str(Path(__file__).with_name("initial.py")))
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
