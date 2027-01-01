"""Post-evaluation hook of the linear codes tasks: saves the codes that reach
the best known minimum distance, once checked independently of the evaluator.

The check shares no code with the evaluators: the rows of the generator matrix
are Python integers, the rank comes from its own elimination, and the 2^k
codewords are enumerated in Gray-code order.
"""

import json
import logging
from pathlib import Path
from typing import List

import numpy as np

from shinka.database import Program

logger = logging.getLogger(__name__)

# The folder of `records_dir` where the codes the check disagrees with are saved
DISAGREEMENTS_DIR = "disagreements"


def gf2_rank(rows: List[int]) -> int:
    pivots: dict[int, int] = {}
    for row in rows:
        while row:
            leading_bit = row.bit_length() - 1
            if leading_bit not in pivots:
                pivots[leading_bit] = row
                break
            row ^= pivots[leading_bit]
    return len(pivots)


def weight_distribution(rows: List[int], length: int) -> List[int]:
    distribution = [0] * (length + 1)
    distribution[0] = 1
    codeword = 0
    for message in range(1, 2 ** len(rows)):
        codeword ^= rows[(message & -message).bit_length() - 1]
        distribution[codeword.bit_count()] += 1
    return distribution


def save_record(*, program: Program, results_dir: Path, records_dir: str, best_known_distance: int) -> None:
    """Saves the code of `program` as JSON in `records_dir` if its minimum
    distance is at least `best_known_distance` and the independent check
    agrees with the evaluator. If it doesn't, the code, the program and both
    results are saved to `records_dir/disagreements/` instead."""
    metrics = program.public_metrics or {}
    if not program.correct or metrics.get("minimum_distance", 0) < best_known_distance:
        return
    with np.load(results_dir / "extra.npz") as extra:
        generator = extra["generator_matrix"]
    dimension, length = generator.shape
    rows = [int("".join(str(int(bit)) for bit in row), 2) for row in generator]
    rank = gf2_rank(rows)
    distribution = weight_distribution(rows, length)
    distance = next((weight for weight in range(1, length + 1) if distribution[weight]), 0)
    reported = (metrics.get("minimum_distance"), metrics.get("minimum_weight_codewords"))
    record = {
        "program_id": program.id,
        "generation": program.generation,
        "length": length,
        "dimension": dimension,
        "minimum_distance": distance,
        "weight_distribution": distribution,
        "generator_rows": ["".join(str(int(bit)) for bit in row) for row in generator],
    }
    if rank != dimension or (distance, distribution[distance]) != reported:
        # kept in the output folder, where it can't be lost in the logs: either
        # the evaluator or the check is wrong, and the program shows which
        path = Path(records_dir) / DISAGREEMENTS_DIR / f"{program.id}.json"
        _write_record(path, {
            **record,
            "rank": rank,
            "evaluated_minimum_distance": reported[0],
            "evaluated_minimum_weight_codewords": reported[1],
            "results_dir": str(results_dir),
            "code": program.code,
        })
        logger.error(
            f"The independent check of program {program.id} disagrees with its evaluation: "
            f"rank {rank} of {dimension}, (d, A_d) = {(distance, distribution[distance])}, "
            f"evaluated as {reported}. Saved to {path}"
        )
        return
    path = Path(records_dir) / f"d{distance}_A{distribution[distance]}_{program.id}.json"
    _write_record(path, record)
    logger.info(f"A [{length}, {dimension}, {distance}] code was checked and saved to {path}")


def _write_record(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2))
