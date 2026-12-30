"""Runs a function of a program in a fresh Python process, with a time limit.

The program is loaded only in that process, so it can't change the code or the
data of the process that evaluates it, and a run that doesn't finish in time is
stopped, with every process it started. The result comes back pickled, and is
read back allowing only numpy arrays and built-in values, so that reading it
can't run code either.

This isolates processes; it is not a sandbox: the program can still use the
file system and the network.
"""

import importlib
import importlib.util
import io
import os
import pickle
import signal
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# The only globals a result may refer to: what pickle needs to rebuild numpy arrays, dtypes and scalars
_ALLOWED_GLOBALS = {
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
}


class _ResultUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> Any:
        if (module, name) in _ALLOWED_GLOBALS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"a result may only contain numpy arrays and built-in values, not {module}.{name}")


def _plain(value: Any) -> Any:
    """`value` with numpy array subclasses (e.g. galois arrays) as plain arrays, in tuples, lists and dicts too."""
    if isinstance(value, np.ndarray):
        return np.asarray(value.view(np.ndarray))
    if isinstance(value, (tuple, list)):
        return type(value)(_plain(item) for item in value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    return value


def _kill_group(process: subprocess.Popen) -> None:
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def run_isolated(
    program_path: str,
    function_name: str,
    kwargs: Dict[str, Any],
    timeout_seconds: float,
    wrapper: Optional[str] = None,
) -> Any:
    """Calls `function_name(**kwargs)` of the program at `program_path` in a
    fresh process and returns its result.

    Args:
        wrapper: A function to call in that process instead, as
            "module:function", with the program's function as its first
            argument and `kwargs`. The module is imported with the caller's
            `sys.path`.

    Raises:
        TimeoutError: if the run took more than `timeout_seconds`.
        RuntimeError: if the run raised an exception (its type and message are
            in the error's message), or returned something other than numpy
            arrays and built-in values.
    """
    with tempfile.TemporaryDirectory() as directory:
        request_path = Path(directory) / "request.pkl"
        reply_path = Path(directory) / "reply.pkl"
        request = {
            "program_path": str(program_path),
            "function_name": function_name,
            "kwargs": kwargs,
            "wrapper": wrapper,
            "sys_path": list(sys.path),
        }
        request_path.write_bytes(pickle.dumps(request))
        process = subprocess.Popen(
            [sys.executable, "-m", "shinka.isolated_run", str(request_path), str(reply_path)],
            start_new_session=True,
        )
        try:
            process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            _kill_group(process)
            raise TimeoutError(f"the run didn't finish within its time limit of {timeout_seconds:g}s, and was stopped")
        except BaseException:
            _kill_group(process)
            raise
        _kill_group(process)  # processes the run started and left running
        if not reply_path.exists():
            raise RuntimeError(f"the run's process exited with code {process.returncode} without a result")
        try:
            status, value = _ResultUnpickler(io.BytesIO(reply_path.read_bytes())).load()
        except pickle.UnpicklingError as error:
            raise RuntimeError(f"the run's result can't be read: {error}") from None
    if status != "ok":
        raise RuntimeError(value)
    return value


def _run_request(request_path: str, reply_path: str) -> None:
    request = pickle.loads(Path(request_path).read_bytes())
    sys.path[:] = request["sys_path"]
    try:
        spec = importlib.util.spec_from_file_location("program", request["program_path"])
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load the program at {request['program_path']}")
        program = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(program)
        function = getattr(program, request["function_name"])
        if request["wrapper"]:
            module_name, wrapper_name = request["wrapper"].split(":")
            result = getattr(importlib.import_module(module_name), wrapper_name)(function, **request["kwargs"])
        else:
            result = function(**request["kwargs"])
        reply = ("ok", _plain(result))
    except BaseException as error:
        reply = ("error", f"{type(error).__name__}: {error}")
    try:
        data = pickle.dumps(reply)
    except Exception as error:
        data = pickle.dumps(("error", f"the run's result can't be sent back: {type(error).__name__}: {error}"))
    temporary = Path(f"{reply_path}.tmp")
    temporary.write_bytes(data)
    os.replace(temporary, reply_path)


if __name__ == "__main__":
    _run_request(sys.argv[1], sys.argv[2])
    # don't wait for threads the program may have left running
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
