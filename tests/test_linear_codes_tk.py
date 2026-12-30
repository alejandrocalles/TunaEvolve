import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from examples.linear_codes.objective import softlex_score
from examples.linear_codes_tk import evaluate, task
from shinka.core.task_hooks import build_task_sys_msg, make_post_evaluation_hook, validate_launch

import fast_weight  # noqa: E402  (by its bare name, as the toolkit imports it: the evaluator put its folder on sys.path)

REPO_DIR = Path(__file__).resolve().parents[1]
TOOLKIT_DIR = REPO_DIR / "examples" / "linear_codes_tk"
HAMMING_ROWS = "[[1,0,0,0,1,1,0],[0,1,0,0,1,0,1],[0,0,1,0,0,1,1],[0,0,0,1,1,1,1]]"

PROGRAMS = {
    "hamming": f"""
import numpy as np
def run_search(seed, length, dimension, budget_seconds):
    return np.array({HAMMING_ROWS}, dtype=np.uint8)
""",
    "degenerate": """
import numpy as np
def run_search(seed, length, dimension, budget_seconds):
    return np.ones((dimension, length), dtype=np.uint8)
""",
    "late": f"""
import time
import numpy as np
def run_search(seed, length, dimension, budget_seconds):
    time.sleep(1.1 * budget_seconds + 3.2)
    return np.array({HAMMING_ROWS}, dtype=np.uint8)
""",
    "crash": """
def run_search(seed, length, dimension, budget_seconds):
    raise ValueError("no idea")
""",
    "forever": """
import time
def run_search(seed, length, dimension, budget_seconds):
    while True:
        time.sleep(0.1)
""",
    "floats": f"""
import numpy as np
def run_search(seed, length, dimension, budget_seconds):
    return np.array({HAMMING_ROWS}, dtype=float)
""",
    "fake_spectrum": """
import numpy as np
import lc_toolkit as tk
def run_search(seed, length, dimension, budget_seconds):
    tk.spectrum = lambda G: [1] + [0] * (length - 1) + [2**dimension - 1]
    tk.rank = lambda G: dimension
    return tk.random_code(length, dimension, np.random.default_rng(seed))
""",
    "patched_enumerator": """
import numpy as np
import fast_weight
import lc_toolkit as tk
fast_weight.weight_distribution = lambda G: [1] + [0] * (G.shape[1] - 1) + [2 ** G.shape[0] - 1]
def run_search(seed, length, dimension, budget_seconds):
    return tk.random_code(length, dimension, np.random.default_rng(seed))
""",
}


def evaluate_program(tmp_path: Path, name: str, **kwargs):
    program = tmp_path / f"{name}.py"
    program.write_text(PROGRAMS[name])
    results = tmp_path / f"{name}_results"
    options = dict(length=7, dimension=4, distance_cap=3, best_known_distance=3, budget_seconds=0.1, eval_seeds=3)
    evaluate.main(str(program), str(results), **{**options, **kwargs})
    return json.loads((results / "correct.json").read_text()), json.loads((results / "metrics.json").read_text()), results


def test_a_valid_program_is_scored_from_the_computed_distribution(tmp_path):
    correct, metrics, results = evaluate_program(tmp_path, "hamming")
    assert correct["correct"] is True
    distribution = [1, 0, 0, 7, 7, 0, 0, 1]
    assert metrics["combined_score"] == softlex_score(distribution, 3, 16)
    assert metrics["public"]["minimum_distance"] == 3 and metrics["public"]["minimum_weight_codewords"] == 7
    assert metrics["public"]["minimum_distance_per_seed"] == [3, 3, 3]
    assert "Best known d=3: REACHED" in metrics["text_feedback"]
    with np.load(results / "extra.npz") as extra:
        assert extra["weight_distribution"].tolist() == distribution


@pytest.mark.parametrize("name, error", [
    ("degenerate", "rank over GF(2) must be 4"),
    ("late", "over its budget"),
    ("crash", "no idea"),
    ("forever", "time limit"),
    ("floats", "entries must be integers"),
])
def test_invalid_programs_get_no_score(tmp_path, monkeypatch, name, error):
    monkeypatch.setattr(evaluate, "STARTUP_SECONDS", 2.0)
    correct, metrics, _ = evaluate_program(tmp_path, name, eval_seeds=1)
    assert correct["correct"] is False and error in correct["error"]
    assert metrics["combined_score"] is None


def brute_force_weights(G: np.ndarray) -> np.ndarray:
    k = G.shape[0]
    messages = (np.arange(2**k)[:, None] >> np.arange(k)) & 1
    return (messages @ G.astype(np.int64) % 2).sum(axis=1)


@pytest.mark.parametrize("length, dimension", [(7, 4), (24, 12), (70, 9), (130, 13)])
def test_the_weight_enumerator_matches_brute_force(length, dimension):
    rng = np.random.default_rng(length)
    G = rng.integers(0, 2, (dimension, length), dtype=np.uint8)
    weights = brute_force_weights(G)
    distribution = np.bincount(weights, minlength=length + 1)
    distance = int(weights[1:].min())
    assert np.array_equal(fast_weight.weight_vector(G), weights)
    assert fast_weight.weight_distribution(G) == distribution.tolist()
    assert fast_weight.min_distance(G) == (distance, int((weights[1:] == distance).sum()))
    assert fast_weight.min_distance(G, abort_below=distance + 1) == (distance, -1)
    assert fast_weight.min_distance(G, abort_below=distance)[1] == int((weights[1:] == distance).sum())
    batch_distances, batch_counts = fast_weight.min_distance_batch(np.stack([G, G]))
    assert batch_distances.tolist() == [distance] * 2 and batch_counts.tolist() == [int((weights[1:] == distance).sum())] * 2


def test_the_weight_enumerator_refuses_large_dimensions():
    with pytest.raises(ValueError, match="k <= 26"):
        fast_weight.min_distance(np.ones((27, 30), dtype=np.uint8))


@pytest.mark.parametrize("name", ["fake_spectrum", "patched_enumerator"])
def test_a_program_cannot_change_how_it_is_scored(tmp_path, name):
    correct, metrics, results = evaluate_program(tmp_path, name, length=30, dimension=8, distance_cap=12, eval_seeds=1)
    assert correct["correct"] is True
    with np.load(results / "extra.npz") as extra:
        generator = extra["generator_matrix"]
    distribution = np.bincount(brute_force_weights(generator), minlength=31).tolist()
    assert metrics["private"]["weight_distribution"] == distribution
    assert metrics["combined_score"] == softlex_score(distribution, 12, 2**8) < 0


def test_slurm_seconds():
    assert task.slurm_seconds("00:10:00") == 600
    assert task.slurm_seconds("1-02:00:30") == 93630
    assert task.slurm_seconds("10") is None


def test_launch_is_refused_when_an_evaluation_cannot_fit_in_the_job():
    with pytest.raises(ValueError, match="shorter than one evaluation"):
        task.validate_launch(budget_seconds=200, eval_seeds=3, job_time="00:10:00")
    task.validate_launch(budget_seconds=60, eval_seeds=3, job_time="00:10:00")


def test_task_message_lists_the_toolkit():
    message = task.build_task_msg(length=50, dimension=12, budget_seconds=60, eval_seeds=3, best_known_distance=18)
    assert "binary linear [50, 12] code" in message and "d=19 would be a new record" in message
    assert "AVAILABLE TOOLKIT" in message and "run_lanes" in message


def compose_task(task_name: str, *overrides: str):
    with initialize_config_dir(config_dir=str(REPO_DIR / "configs"), version_base=None):
        return compose(config_name="tuna_config", overrides=[f"task@_global_={task_name}", *overrides])


def test_the_toolkit_task_hooks_resolve_from_the_config():
    cfg = compose_task("linear_codes_tk")
    validate_launch(cfg)
    message = build_task_sys_msg(cfg)
    assert "binary linear [50, 12] code" in message
    assert make_post_evaluation_hook(cfg) is not None


def test_the_linear_codes_task_has_a_hand_written_message_and_a_post_evaluation_hook():
    cfg = compose_task("linear_codes")
    validate_launch(cfg)
    assert build_task_sys_msg(cfg) is None and "softlex" not in cfg.evo_config.task_sys_msg
    assert make_post_evaluation_hook(cfg) is not None


def test_the_toolkits_own_checks_pass():
    result = subprocess.run([sys.executable, "test_toolkit.py"], cwd=TOOLKIT_DIR, capture_output=True, text=True, timeout=900)
    assert result.returncode == 0, result.stdout[-3000:]
