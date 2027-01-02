import importlib.util
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

from examples.linear_codes import evaluate, records
from examples.linear_codes.objective import minimum_distance, softlex_score
from shinka.database import Program

TASK_DIR = Path(evaluate.__file__).parent
HAMMING_7_4 = np.array(
    [[1, 0, 0, 0, 1, 1, 0],
     [0, 1, 0, 0, 1, 0, 1],
     [0, 0, 1, 0, 0, 1, 1],
     [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)
HAMMING_7_4_DISTRIBUTION = [1, 0, 0, 7, 7, 0, 0, 1]


def systematic_code(rng: np.random.Generator) -> np.ndarray:
    return np.hstack([np.eye(evaluate.DIMENSION, dtype=np.uint8),
                      rng.integers(0, 2, (evaluate.DIMENSION, evaluate.LENGTH - evaluate.DIMENSION), dtype=np.uint8)])


def load_initial_program():
    spec = importlib.util.spec_from_file_location("initial_program", TASK_DIR / "initial.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_softlex_orders_codes_by_distance_then_low_weight_counts():
    rng = random.Random(0)

    def lexicographic_key(distribution):
        return tuple(-count for count in distribution[1:19])

    for _ in range(300):
        first, second = [1] + [0] * 50, [1] + [0] * 50
        for distribution in (first, second):
            distance = rng.randint(8, 18)
            distribution[distance] = rng.randint(1, 4095)
            distribution[distance + 1] = rng.randint(0, 4095)
        if lexicographic_key(first) != lexicographic_key(second):
            assert (softlex_score(first, 18, 4096) > softlex_score(second, 18, 4096)) == (
                lexicographic_key(first) > lexicographic_key(second))


def test_softlex_value_and_cap():
    distribution = [1] + [0] * 50
    distribution[19] = 5
    assert softlex_score(distribution, 18, 4096) == 0.0
    distribution[14], distribution[16] = 2, 37
    expected = 14 - 18 - math.log(2 + 37 / 4096**2, 4096)
    assert softlex_score(distribution, 18, 4096) == pytest.approx(expected, abs=1e-12)
    assert math.isfinite(softlex_score([1, 0, 3] + [0] * 400, 300, 2**24))


def test_minimum_distance():
    assert minimum_distance(HAMMING_7_4_DISTRIBUTION) == 3
    assert minimum_distance([1, 0, 0]) == 0


def test_weight_distribution():
    assert evaluate.weight_distribution(HAMMING_7_4).tolist() == HAMMING_7_4_DISTRIBUTION


@pytest.mark.parametrize("output, error", [
    ([np.zeros((12, 50)), None], "must return a tuple"),
    ((np.zeros((12, 50)),), "must return a tuple"),
    ((np.ones((12, 50)).tolist(), None), "numpy array"),
    ((np.ones((12, 50), dtype=float), None), "integers"),
    ((np.ones((12, 49), dtype=int), None), "shape"),
    ((np.full((12, 50), 2), None), "0 or 1"),
    ((np.ones((12, 50), dtype=int), None), "rank"),
])
def test_invalid_outputs_are_rejected(output, error):
    valid, message = evaluate.validate(output)
    assert not valid and error in message


def test_valid_output_is_accepted():
    assert evaluate.validate((systematic_code(np.random.default_rng(0)), None)) == (True, None)
    assert evaluate.validate((systematic_code(np.random.default_rng(0)).astype(bool), None)) == (True, None)


def test_the_score_comes_from_the_computed_distribution(tmp_path):
    generator = systematic_code(np.random.default_rng(1))
    computed = evaluate.weight_distribution(generator)
    honest = evaluate.aggregate([(generator, computed)], str(tmp_path))
    claimed = np.zeros_like(computed)
    claimed[0], claimed[-1] = 1, 2**12 - 1
    lying = evaluate.aggregate([(generator, claimed)], str(tmp_path))
    assert lying["combined_score"] == honest["combined_score"] == softlex_score(computed, 18, 4096)
    assert honest["private"]["reported_weight_distribution_matches"] is True
    assert lying["private"]["reported_weight_distribution_matches"] is False
    assert honest["public"]["minimum_distance"] == minimum_distance(computed)
    with np.load(tmp_path / "extra.npz") as extra:
        assert np.array_equal(extra["generator_matrix"], generator)
        assert np.array_equal(extra["weight_distribution"], computed)


def test_an_invalid_output_gets_no_score(tmp_path):
    assert evaluate.aggregate([(np.ones((12, 50), dtype=int), None)], str(tmp_path))["combined_score"] is None


def test_the_initial_program_does_nothing_on_import_and_matches_the_evaluator(capsys):
    program = load_initial_program()
    assert capsys.readouterr().out == ""
    assert (program.LENGTH, program.DIMENSION, program.DISTANCE_CAP) == (
        evaluate.LENGTH, evaluate.DIMENSION, evaluate.DISTANCE_CAP)
    generator = systematic_code(np.random.default_rng(2))
    distribution = evaluate.weight_distribution(generator)
    assert np.array_equal(program.weight_distribution(generator), distribution)
    assert program.score(generator) == softlex_score(distribution, 18, 4096)


def test_the_initial_program_is_correct(tmp_path):
    evaluate.main(str(TASK_DIR / "initial.py"), str(tmp_path))
    assert json.loads((tmp_path / "correct.json").read_text())["correct"] is True
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["private"]["reported_weight_distribution_matches"] is True
    assert -18 < metrics["combined_score"] <= 0


def test_independent_check():
    rows = [int("".join(map(str, row)), 2) for row in HAMMING_7_4]
    assert records.gf2_rank(rows) == 4 and records.gf2_rank(rows + [rows[0] ^ rows[1]]) == 4
    assert records.weight_distribution(rows, 7) == HAMMING_7_4_DISTRIBUTION


def evaluated_program(tmp_path: Path, public_metrics: dict) -> Program:
    np.savez(tmp_path / "extra.npz", generator_matrix=HAMMING_7_4, weight_distribution=HAMMING_7_4_DISTRIBUTION)
    return Program(id="p", code="", correct=True, combined_score=0.0, public_metrics=public_metrics, generation=4)


def test_records_save_checked_codes_that_reach_the_best_known_distance(tmp_path):
    program = evaluated_program(tmp_path, {"minimum_distance": 3, "minimum_weight_codewords": 7})
    records.save_record(program=program, results_dir=tmp_path, records_dir=str(tmp_path / "records"), best_known_distance=3)
    [record_file] = (tmp_path / "records").iterdir()
    record = json.loads(record_file.read_text())
    assert record_file.name == "d3_A7_p.json"
    assert record["weight_distribution"] == HAMMING_7_4_DISTRIBUTION and record["generation"] == 4


def test_records_skip_codes_below_the_best_known_distance(tmp_path):
    program = evaluated_program(tmp_path, {"minimum_distance": 3, "minimum_weight_codewords": 7})
    records.save_record(program=program, results_dir=tmp_path, records_dir=str(tmp_path / "records"), best_known_distance=4)
    assert not (tmp_path / "records").exists()


def test_records_refuse_codes_the_check_disagrees_with(tmp_path):
    program = evaluated_program(tmp_path, {"minimum_distance": 4, "minimum_weight_codewords": 7})
    records.save_record(program=program, results_dir=tmp_path, records_dir=str(tmp_path / "records"), best_known_distance=3)
    # not saved as a record, but kept as a disagreement
    assert [path.name for path in (tmp_path / "records").iterdir()] == [records.DISAGREEMENTS_DIR]
    [saved] = (tmp_path / "records" / records.DISAGREEMENTS_DIR).iterdir()
    disagreement = json.loads(saved.read_text())
    assert saved.name == "p.json"
    assert (disagreement["minimum_distance"], disagreement["evaluated_minimum_distance"]) == (3, 4)
    assert disagreement["rank"] == 4 and disagreement["weight_distribution"] == HAMMING_7_4_DISTRIBUTION


def test_a_program_that_never_ends_is_stopped(tmp_path):
    program = tmp_path / "forever.py"
    program.write_text("import time\ndef run_codes():\n    while True:\n        time.sleep(0.1)\n")
    evaluate.main(str(program), str(tmp_path / "results"), run_timeout_seconds=2)
    correct = json.loads((tmp_path / "results" / "correct.json").read_text())
    assert correct["correct"] is False and "time limit" in correct["error"]
