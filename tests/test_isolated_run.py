import json
import os
import time
from pathlib import Path

import numpy as np
import pytest

from shinka.core import run_shinka_eval
from shinka.isolated_run import run_isolated


def write_program(tmp_path: Path, code: str) -> str:
    path = tmp_path / "program.py"
    path.write_text(code)
    return str(path)


def double_twice(function, value):
    return function(value=2 * value)


def test_the_result_comes_back_with_array_subclasses_as_plain_arrays(tmp_path):
    program = write_program(tmp_path, """
import numpy as np
class Marked(np.ndarray):
    pass
def run(value):
    return {"array": np.arange(value).view(Marked), "values": (value, [np.int64(value)])}
""")
    result = run_isolated(program, "run", {"value": 3}, timeout_seconds=60)
    assert type(result["array"]) is np.ndarray and result["array"].tolist() == [0, 1, 2]
    assert result["values"] == (3, [3])


def test_a_wrapper_is_called_with_the_function(tmp_path):
    program = write_program(tmp_path, "def run(value):\n    return value + 1\n")
    assert run_isolated(program, "run", {"value": 3}, 60, wrapper=f"{__name__}:double_twice") == 7


def test_the_program_is_not_loaded_in_this_process(tmp_path):
    program = write_program(tmp_path, """
import os
os.environ["ISOLATED_RUN_MARKER"] = "set by the program"
def run():
    return os.environ["ISOLATED_RUN_MARKER"]
""")
    assert run_isolated(program, "run", {}, 60) == "set by the program"
    assert "ISOLATED_RUN_MARKER" not in os.environ


def test_exceptions_are_reported(tmp_path):
    program = write_program(tmp_path, "def run():\n    raise ValueError('no idea')\n")
    with pytest.raises(RuntimeError, match="ValueError: no idea"):
        run_isolated(program, "run", {}, 60)


def test_a_result_that_would_run_code_when_read_is_refused(tmp_path):
    program = write_program(tmp_path, """
class Payload:
    def __reduce__(self):
        return (print, ("this must not run in the evaluator",))
def run():
    return Payload()
""")
    with pytest.raises(RuntimeError, match="only contain numpy arrays and built-in values"):
        run_isolated(program, "run", {}, 60)


def test_a_run_that_is_too_long_is_stopped_with_the_processes_it_started(tmp_path):
    pid_file = tmp_path / "child.pid"
    program = write_program(tmp_path, f"""
import subprocess, time
def run():
    child = subprocess.Popen(["sleep", "60"])
    open({str(pid_file)!r}, "w").write(str(child.pid))
    while True:
        time.sleep(0.1)
""")
    start = time.monotonic()
    with pytest.raises(TimeoutError, match="time limit of 2s"):
        run_isolated(program, "run", {}, timeout_seconds=2)
    assert time.monotonic() - start < 10
    grandchild = int(pid_file.read_text())
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(grandchild, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        pytest.fail("the process started by the run is still running")


def test_run_shinka_eval_stops_a_run_that_hangs(tmp_path):
    program = write_program(tmp_path, "import time\ndef run(seed):\n    while True:\n        time.sleep(0.1)\n")
    metrics, correct, error = run_shinka_eval(
        program, str(tmp_path / "results"), "run", num_runs=1, run_timeout_seconds=2,
        aggregate_metrics_fn=lambda results: {"combined_score": 1.0},
    )
    assert not correct and "time limit" in error and metrics["combined_score"] is None
    assert json.loads((tmp_path / "results" / "correct.json").read_text())["correct"] is False


def test_run_wrapper_needs_isolated_runs(tmp_path):
    program = write_program(tmp_path, "def run(seed):\n    return seed\n")
    with pytest.raises(ValueError, match="run_timeout_seconds"):
        run_shinka_eval(program, str(tmp_path), "run", num_runs=1, run_wrapper=f"{__name__}:double_twice")
