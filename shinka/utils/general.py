import json
from pathlib import Path
import logging

logger = logging.getLogger(__name__)


def load_results(results_dir: str):
    """
    Loads results from the specified directory.

    Args:
        results_dir: The directory containing the results.

    Returns:
        dict: A dictionary containing the loaded results: the job logs
        (`stdout_log`, `stderr_log`), the content of `correct.json`
        (`correct`) and of `metrics.json` (`metrics`). `correct` and
        `metrics` are `None` if the file is missing or unreadable, so that a
        job that wrote nothing (crashed, killed, timed out) can be told apart
        from one that reported an incorrect program. `timed_out` and
        `cancelled` say whether the job was killed for its time limit or
        cancelled: `None` (unknown) here, the job monitors fill them in when
        they know.
    """
    loaded_results = {
        "correct": None,
        "metrics": None,
        "timed_out": None,
        "cancelled": None,
    }
    results_dir_path = Path(results_dir)

    stdout_log_path = results_dir_path / "job_log.out"
    if stdout_log_path.exists():
        with open(stdout_log_path, "r") as f:
            loaded_results["stdout_log"] = f.read()
    else:
        loaded_results["stdout_log"] = ""

    stderr_log_path = results_dir_path / "job_log.err"
    if stderr_log_path.exists():
        with open(stderr_log_path, "r") as f:
            loaded_results["stderr_log"] = f.read()
    else:
        loaded_results["stderr_log"] = ""

    metrics_file_path = results_dir_path / "metrics.json"
    if metrics_file_path.exists():
        with open(metrics_file_path, "r") as f:
            try:
                loaded_results["metrics"] = json.load(f)
            except json.JSONDecodeError:
                file_path_str = str(metrics_file_path)
                warning_msg = f"Could not decode JSON from {file_path_str}"
                logger.warning(warning_msg)
    else:
        file_path_str = str(metrics_file_path)
        warning_msg = f"Metrics file not found at {file_path_str}"
        logger.warning(warning_msg)

    correct_file_path = results_dir_path / "correct.json"
    if correct_file_path.exists():
        with open(correct_file_path, "r") as f:
            try:
                loaded_results["correct"] = json.load(f)
            except json.JSONDecodeError:
                logger.warning(f"Could not decode JSON from {correct_file_path}")
    else:
        logger.warning(f"Correctness file not found at {correct_file_path}")

    return loaded_results


def parse_time_to_seconds(time_str: str) -> int:
    """Converts hh:mm:ss to seconds."""
    parts = time_str.split(":")
    if len(parts) != 3:
        raise ValueError("Time format must be hh:mm:ss")
    h, m, s = [int(p) for p in parts]
    return h * 3600 + m * 60 + s
