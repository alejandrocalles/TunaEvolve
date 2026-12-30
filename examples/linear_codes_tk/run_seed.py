"""Runs one seed of a program of the toolkit task, in the process that
`shinka.isolated_run` starts for it (see `evaluate.py`)."""

import time
from typing import Any, Callable, Dict, Optional

import fast_weight
import lc_toolkit as tk


def run_seed(run_search: Callable[..., Any], threads: Optional[int] = None, **kwargs: Any) -> Dict[str, Any]:
    """The program's matrix, the seconds `run_search` took, and the lanes it reported."""
    if threads:
        fast_weight.set_threads(threads)
    tk.telemetry_reset()
    start = time.monotonic()
    generator = run_search(**kwargs)
    return {"generator": generator, "seconds": time.monotonic() - start, "telemetry": tk.telemetry()}
