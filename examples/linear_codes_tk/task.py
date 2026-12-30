"""Launch hooks of the toolkit task (see `shinka.core.task_hooks`).

The system message built by `build_task_msg` lists the toolkit's API as
generated from the toolkit itself, so it can't drift from what the program
gets.
"""

import re
import sys
from pathlib import Path
from typing import Optional

TOOLKIT_DIR = Path(__file__).resolve().parent
if str(TOOLKIT_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLKIT_DIR))

import fast_weight  # noqa: E402
import lc_toolkit as tk  # noqa: E402

from examples.linear_codes_tk.evaluate import seconds_limit, seed_timeout  # noqa: E402

# Seconds a job needs besides running the seeds (start-up, scoring, feedback)
JOB_OVERHEAD_SECONDS = 60


def slurm_seconds(duration: str) -> Optional[int]:
    """The number of seconds of a Slurm time limit written [days-]hours:minutes:seconds,
    or `None` in any other format."""
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d\d):(\d\d)", str(duration).strip())
    if match is None:
        return None
    days, hours, minutes, seconds = (int(group or 0) for group in match.groups())
    return ((days * 24 + hours) * 60 + minutes) * 60 + seconds


def validate_launch(budget_seconds: float, eval_seeds: int, job_time: Optional[str] = None) -> None:
    """Refuses to launch a run whose evaluations can't succeed, and compiles
    the toolkit's weight enumerator, which fills numba's cache for evaluation
    nodes with the same CPU.

    Args:
        job_time: The time limit of an evaluation job, if it has one.

    Raises:
        ValueError: if one evaluation (every seed run to its limit) can't
            finish within `job_time`.
    """
    needed = int(eval_seeds * seed_timeout(budget_seconds)) + JOB_OVERHEAD_SECONDS
    limit = slurm_seconds(job_time) if job_time else None
    if limit is not None and limit < needed:
        raise ValueError(
            f"The job time limit {job_time} ({limit}s) is shorter than one evaluation: "
            f"{eval_seeds} seed(s) of up to {seed_timeout(budget_seconds):.0f}s each, plus {JOB_OVERHEAD_SECONDS}s = {needed}s. "
            "Raise the job's time, or lower budget_seconds or eval_seeds."
        )
    fast_weight.compile_all()


def build_task_msg(
    length: int,
    dimension: int,
    budget_seconds: float,
    eval_seeds: int,
    best_known_distance: Optional[int] = None,
) -> str:
    n, k = length, dimension
    goal = (
        f"The best known distance is d={best_known_distance}: match it, and note that d={best_known_distance + 1} "
        "would be a new record. "
        if best_known_distance
        else "Find the largest distance you can. "
    )
    return f"""You are an expert in algebraic coding theory and computational search.

TASK: construct a binary linear [{n}, {k}] code with the largest possible minimum distance d (among codes with equal d,
fewer minimum-weight words A_d is better). {goal}The Griesmer bound allows d <= {tk.griesmer_max_d(n, k)}, which says
nothing about what is achievable.

WHAT YOU EVOLVE: the function `search(n, k, budget, rng, tk)`. It must return a ({k}, {n}) numpy array of 0/1 with rank {k}.
It has a strict wall-clock `budget` of {budget_seconds:.0f} seconds (a tk.Budget). A program that raises an exception,
returns an invalid matrix or runs more than {seconds_limit(budget_seconds) - budget_seconds:.0f} seconds over its budget
gets no score, so always keep a valid fallback and check budget.expired() in loops. The evaluator recomputes the exact
weight distribution of the matrix you return and ignores anything the program claims.

HOW YOU ARE SCORED: the program is run with {eval_seeds} different seeds, one after another, each with the full budget; the
fitness is the MEDIAN of the per-seed scores (d first, then fewer minimum-weight words). A program that reaches a good
code only on one seed in three scores like one that never does, so prefer constructions that work every time over lucky
ones. The feedback shows d for every seed and, when the program reports them (tk.run_lanes does it for you), what each
lane achieved and how long it took: use that to move time away from lanes that return nothing.

HOW TO IMPROVE: look at the exact feedback (d, A_d, lowest weights), then change the CONSTRUCTION, not constants:
which code family, which parameters, which parent to cut down, how the budget is split between lanes. The families in the
toolkit are starting points, not a menu. The primitives at the end of its API (kernels and linear systems over GF(2),
GF(2^s) arithmetic, subfield subcodes, concatenation, codes closed under a chosen permutation group, exact low-weight
words) are there so that you can assemble a construction of your own, from any area of mathematics that produces
generator matrices (algebra, groups and symmetry, geometry, designs, graphs, product and composition constructions) or
from a combination of them, and then hand it to the toolkit's operators and search to finish it. Do not rewrite helper
functions that already exist in the toolkit. Do not spend the whole budget polishing one matrix: polishing rarely changes
the family of a code, while a better family or parameter choice often gains several units of distance.

{tk.prompt_text()}"""
