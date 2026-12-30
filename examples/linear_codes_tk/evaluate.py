"""Evaluator of the toolkit task: binary linear codes searched with the toolkit
in this folder (see README.md).

The program's `run_search(seed, length, dimension, budget_seconds)` returns a
generator matrix. It is run once per seed, one seed after another, each with
the full budget and in a process of its own (see `run_seed.py`): the program
is never loaded in the evaluator's process, so it can't change how it's
scored, and a seed's process is stopped after `seed_timeout`. The matrix of
every seed is checked (shape, integer 0/1 entries, rank), and a seed whose
search runs over its budget by more than a margin makes the program invalid. Each code is scored with the softlex objective from the
weight distribution computed here (see `examples/linear_codes/objective.py`),
and the program's score is the median over the seeds.

The public metrics and `extra.npz` describe the code of the best seed, so a
code found on one seed only isn't lost.

Run on its own from the repository root:
`uv run python -m examples.linear_codes_tk.evaluate --results_dir <dir>`.
"""

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

TOOLKIT_DIR = Path(__file__).resolve().parent
if str(TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLKIT_DIR))

import fast_weight  # noqa: E402
import lc_toolkit as tk  # noqa: E402

from examples.linear_codes.objective import minimum_distance, softlex_score  # noqa: E402
from shinka.core import run_shinka_eval  # noqa: E402

# A seed's search may run for at most OVERRUN_FACTOR * budget + OVERRUN_SECONDS
OVERRUN_FACTOR = 1.1
OVERRUN_SECONDS = 3.0
# Seconds a seed's process may take besides the search (start-up, imports, numba's cache)
STARTUP_SECONDS = 30.0


def seconds_limit(budget_seconds: float) -> float:
    return OVERRUN_FACTOR * budget_seconds + OVERRUN_SECONDS


def seed_timeout(budget_seconds: float) -> float:
    """The time after which a seed's process is stopped."""
    return seconds_limit(budget_seconds) + STARTUP_SECONDS


def generator_matrix_error(generator: Any, length: int, dimension: int) -> Optional[str]:
    """Why `generator` isn't a valid generator matrix of a [length, dimension]
    code, or `None`."""
    if not isinstance(generator, np.ndarray):
        return f"it must be a numpy array, got {type(generator).__name__}"
    if generator.dtype != np.bool_ and not np.issubdtype(generator.dtype, np.integer):
        return f"its entries must be integers, got dtype {generator.dtype}"
    if generator.shape != (dimension, length):
        return f"its shape must be ({dimension}, {length}), got {generator.shape}"
    if not np.isin(generator, (0, 1)).all():
        return "its entries must be 0 or 1"
    rank = tk.rank(generator)
    if rank != dimension:
        return f"its rank over GF(2) must be {dimension}, got {rank}"
    return None


def lane_feedback(telemetry_per_seed: List[list]) -> str:
    """One line per seed, with an entry per lane the program reported through
    tk.run_lanes or tk.note: best d and A_d, seconds used / allocated, why a
    lane returned nothing, and its free-text info."""
    lines = []
    for seed_index, telemetry in enumerate(telemetry_per_seed):
        entries = []
        for lane in telemetry:
            clock = f" [{lane['seconds']}/{lane['alloc']}s]" if lane.get("alloc") is not None else f" [{lane['seconds']}s]"
            if lane.get("error"):
                entry = f"{lane['lane']}: ERROR {lane['error'][:110]}"
            elif lane.get("d") is None:
                entry = f"{lane['lane']}: nothing" + (f" ({lane['why']})" if lane.get("why") else "")
            else:
                entry = f"{lane['lane']}: d={lane['d']} A={lane['a']}" + (f" ({lane['why']})" if lane.get("why") else "")
            entries.append(entry + clock + (f" {{{lane['info']}}}" if lane.get("info") else ""))
        if entries:
            lines.append(f"  seed {seed_index}: " + " | ".join(entries)[:1000])
    return "Lanes (seconds used/allocated):\n" + "\n".join(lines) if lines else ""


def score_codes(
    generators: List[np.ndarray],
    results_dir: str,
    length: int,
    dimension: int,
    distance_cap: int,
    best_known_distance: Optional[int],
    telemetry_per_seed: List[list],
) -> Dict[str, Any]:
    base = 2**dimension
    seeds = []
    for generator in generators:
        generator = np.asarray(generator, dtype=np.uint8)
        distribution = [int(count) for count in tk.spectrum(generator)]
        distance = minimum_distance(distribution)
        seeds.append({
            "score": softlex_score(distribution, distance_cap, base),
            "distance": distance,
            "distribution": distribution,
            "generator": generator,
        })
    scores = [seed["score"] for seed in seeds]
    fitness = float(np.median(scores))
    best = max(seeds, key=lambda seed: seed["score"])
    median = sorted(seeds, key=lambda seed: seed["score"])[len(seeds) // 2]
    np.savez(
        Path(results_dir) / "extra.npz",
        generator_matrix=best["generator"],
        weight_distribution=np.asarray(best["distribution"], dtype=np.int64),
    )

    d, a_d = median["distance"], median["distribution"][median["distance"]]
    a_next = median["distribution"][d + 1] if d + 1 <= length else 0
    feedback = [
        f"[{length},{dimension}] fitness = median over {len(seeds)} seed(s) of the score "
        f"{[round(score, 4) for score in scores]} = {fitness:.4f} "
        f"(score = d - {distance_cap} - log_B(A_d + A_(d+1)/B + ...), B = {base}; 0 only if d > {distance_cap}; "
        f"median seed d={d}, A_d={a_d})"
        + (" (with 2 seeds the median is the mean: a code found on one seed counts half)." if len(seeds) == 2 else "."),
        "Per seed: " + " | ".join(
            f"seed {index}: d={seed['distance']} A_d={seed['distribution'][seed['distance']]}"
            for index, seed in enumerate(seeds)
        ) + ".",
    ]
    profile = tk.profile(median["generator"])
    feedback.append(
        f"Code of the median seed (A_(d+1)={a_next}; lowest weights {profile['lowest']}): "
        + ("every weight is even" if profile["even"] else "has odd weights")
        + (f"; its {a_d} minimum-weight words touch {profile['touched']} of {length} coordinates, "
           f"at most {profile['max_through_coord']} through one coordinate." if "touched" in profile else ".")
    )
    if best_known_distance:
        feedback.append(
            f"Best known d={best_known_distance}: "
            + ("REACHED" if d >= best_known_distance else f"{best_known_distance - d} short") + "."
        )
    feedback.append(f"Griesmer bound allows d<={tk.griesmer_max_d(length, dimension)} (not a yardstick).")
    try:
        lanes = lane_feedback(telemetry_per_seed)
    except Exception:
        lanes = "Lanes: the reported telemetry can't be read."
    if lanes:
        feedback.append(lanes)

    return {
        "combined_score": fitness,
        "public": {
            "minimum_distance": best["distance"],
            "minimum_weight_codewords": best["distribution"][best["distance"]],
            "median_minimum_distance": d,
            "minimum_distance_per_seed": [seed["distance"] for seed in seeds],
        },
        "private": {
            "score_per_seed": scores,
            "weight_distribution": best["distribution"],
        },
        "text_feedback": "\n".join(feedback),
    }


def main(
    program_path: str,
    results_dir: str,
    length: int,
    dimension: int,
    distance_cap: int,
    best_known_distance: Optional[int] = None,
    budget_seconds: float = 60.0,
    eval_seeds: int = 3,
    seed: int = 0,
    threads: Optional[int] = None,
) -> None:
    """Evaluates the program of a [length, dimension] code search.

    Args:
        distance_cap: The cap T of the softlex objective: every code with
            minimum distance above it scores 0, the best score.
        best_known_distance: Shown in the feedback, if given.
        budget_seconds: The wall-clock budget of each seed.
        eval_seeds: The number of seeds, run one after another.
        seed: The first seed; the others follow it.
        threads: The number of threads of the toolkit's weight enumerator
            (all the CPUs if unset).
    """
    if threads:
        fast_weight.set_threads(threads)
    os.makedirs(results_dir, exist_ok=True)
    validated_seeds: List[int] = []
    validation_errors: List[str] = []

    def run_kwargs(seed_index: int) -> Dict[str, Any]:
        return {
            "seed": seed + seed_index,
            "length": length,
            "dimension": dimension,
            "budget_seconds": budget_seconds,
            "threads": threads,
        }

    def seed_error(seed_index: int, run: Any) -> Optional[str]:
        # the program controls the process the seed runs in, so even the structure of its reply is checked
        if not isinstance(run, dict) or not {"generator", "seconds", "telemetry"} <= run.keys():
            return f"Seed {seed_index} returned no valid reply"
        error = generator_matrix_error(run["generator"], length, dimension)
        if error is not None:
            return f"Seed {seed_index} returned an invalid generator matrix: {error}"
        seconds = run["seconds"]
        if not isinstance(seconds, float) or not seconds <= seconds_limit(budget_seconds):
            return (
                f"Seed {seed_index} took {seconds:.1f}s, over its budget of {budget_seconds:g}s "
                f"(limit {seconds_limit(budget_seconds):.0f}s). Split the budget into slices (budget.slice) "
                "and check budget.expired() inside every loop."
            )
        return None

    def validate(run: Any) -> Tuple[bool, Optional[str]]:
        error = seed_error(len(validated_seeds), run)
        validated_seeds.append(len(validated_seeds))
        if error is not None:
            validation_errors.append(error)
        return error is None, error

    def aggregate(runs: List[Any]) -> Dict[str, Any]:
        if validation_errors:
            # run_shinka_eval reports the validation error, and the program gets no score
            return {"combined_score": None}
        telemetry_per_seed = [run["telemetry"] if isinstance(run["telemetry"], list) else [] for run in runs]
        return score_codes(
            [run["generator"] for run in runs], results_dir, length, dimension, distance_cap, best_known_distance,
            telemetry_per_seed,
        )

    metrics, correct, error = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_search",
        num_runs=eval_seeds,
        get_experiment_kwargs=run_kwargs,
        validate_fn=validate,
        aggregate_metrics_fn=aggregate,
        # each seed runs in its own process: the program can't change how it's scored, and can't run forever
        run_timeout_seconds=seed_timeout(budget_seconds),
        run_wrapper="run_seed:run_seed",
    )
    print(f"Correct: {correct}" + (f" ({error})" if error else ""))
    for name, value in metrics.items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluates a program of the toolkit task")
    parser.add_argument("--program_path", default=str(TOOLKIT_DIR / "initial.py"))
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--length", type=int, default=50)
    parser.add_argument("--dimension", type=int, default=12)
    parser.add_argument("--distance_cap", type=int, default=18)
    parser.add_argument("--best_known_distance", type=int, default=18)
    parser.add_argument("--budget_seconds", type=float, default=60.0)
    parser.add_argument("--eval_seeds", type=int, default=3)
    args = parser.parse_args()
    main(
        args.program_path,
        args.results_dir,
        length=args.length,
        dimension=args.dimension,
        distance_cap=args.distance_cap,
        best_known_distance=args.best_known_distance,
        budget_seconds=args.budget_seconds,
        eval_seeds=args.eval_seeds,
    )
