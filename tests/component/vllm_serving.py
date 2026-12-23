"""Component test: serving a model with vLLM.

Starts a `VLLMServer` like the launcher does, checks that it becomes ready,
lists the model and answers a query made through the same client code as the
runner, then stops it. The server's stdout and stderr are streamed into the
test log (lines prefixed with `vllm |`), so a slow or failed startup can be
diagnosed from the test output alone; they are also kept in `vllm_logs/`.

Requirements:
    - a GPU with enough memory for the model
    - access to the model weights (`hf auth login` for gated models)
    - port 8000 free (the client of `local-` models expects the server there)

Usage:
    uv run tests/component/vllm_serving.py --model google/gemma-3-4b-it
    uv run tests/component/vllm_serving.py --model path/to/trained/model --served-model-name google/gemma-3-4b-it
    uv run tests/component/vllm_serving.py --model google/gemma-3-4b-it --startup-timeout 900
"""
import argparse
import datetime
import json
import logging
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

from dotenv import load_dotenv

TEST_NAME = "vllm_serving"
COMPONENT_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = COMPONENT_DIR / "outputs"
REPO_ROOT = COMPONENT_DIR.parent.parent

load_dotenv(REPO_ROOT / ".env")

# the default port of VLLMConfig
PORT = 8000

EXIT_PASSED, EXIT_FAILED, EXIT_SKIPPED = 0, 1, 77

logger = logging.getLogger(TEST_NAME)


# ==============================================================================
#       Test harness
# ==============================================================================

def create_output_dir() -> Path:
    output_dir = OUTPUTS_DIR / TEST_NAME / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True)
    return output_dir


def setup_logging(output_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "component_test.log")],
        force=True,
    )


def skip(reason: str) -> NoReturn:
    logger.warning(f"SKIPPED: {reason}")
    sys.exit(EXIT_SKIPPED)


class Checks:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.results: List[Dict[str, Any]] = []

    def check(self, description: str, passed: bool, details: str = "") -> None:
        self.results.append({"check": description, "passed": bool(passed), "details": details})
        log = logger.info if passed else logger.error
        log(f"[{'PASS' if passed else 'FAIL'}] {description}" + (f" ({details})" if details else ""))

    def finish(self) -> NoReturn:
        failed = [r for r in self.results if not r["passed"]]
        status = "FAILED" if failed or not self.results else "PASSED"
        lines = [f"{TEST_NAME}: {status} ({len(self.results) - len(failed)}/{len(self.results)} checks)"]
        lines += [f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}" + (f"  ({r['details']})" if r["details"] else "")
                  for r in self.results]
        (self.output_dir / "summary.txt").write_text("\n".join(lines) + "\n")
        logger.info("\n" + "\n".join(lines) + f"\nOutputs: {self.output_dir}")
        sys.exit(EXIT_FAILED if status == "FAILED" else EXIT_PASSED)


class LogStreamer:
    """Streams the lines appended to the server's log files into the test log."""

    def __init__(self, log_dir: Path, file_names=("vllm.out", "vllm.err")):
        self.paths = [log_dir / name for name in file_names]
        self.vllm_logger = logging.getLogger("vllm")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._stop.set()
        self._thread.join(timeout=5)

    def _run(self) -> None:
        handles: Dict[Path, Any] = {}
        while True:
            stopping = self._stop.is_set()  # read the files once more after stopping
            for path in self.paths:
                if path not in handles and path.exists():
                    handles[path] = open(path, "r", errors="replace")
                handle = handles.get(path)
                if handle is None:
                    continue
                for line in iter(handle.readline, ""):
                    # vLLM's progress bars use carriage returns, keep the last state
                    line = line.rstrip("\n").split("\r")[-1].rstrip()
                    if line:
                        self.vllm_logger.info(f"vllm | {path.suffix[1:]} | {line}")
            if stopping:
                break
            time.sleep(0.5)
        for handle in handles.values():
            handle.close()


# ==============================================================================
#       Test
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id or local path of the model to serve")
    parser.add_argument("--served-model-name", default=None, help="Name the model is served under (default: --model)")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument(
        "--vllm-dtype",
        choices=["auto", "bfloat16", "float", "float16", "float32", "half"],
        default=None,
        help="dtype of the served model's weights in vLLM (default: VLLMConfig's)",
    )
    parser.add_argument(
        "--max-model-len",
        type=lambda value: int(value) if value.isdigit() else value,
        default=None,
        help="Context length, as tokens or in vLLM's format, e.g. 4096 or 8K (default: VLLMConfig's)",
    )
    parser.add_argument("--startup-timeout", type=int, default=600, help="Seconds to wait for the server")
    parser.add_argument("--max-tokens", type=int, default=512, help="Output token limit of the test query")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = create_output_dir()
    setup_logging(output_dir)
    (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    import torch
    from shinka.utils.cuda_env import diagnose

    cuda = diagnose()
    if not cuda.gpus:
        skip("requires a GPU" + (f"\n{cuda.format()}" if cuda.errors else ""))
    if cuda.errors or not torch.cuda.is_available():
        logger.error(f"FAILED: a GPU was found, but it can't be used\n{cuda.format()}")
        sys.exit(EXIT_FAILED)

    from shinka.vllm import VLLMConfig, VLLMServer
    from shinka.llm.client import set_local_vllm_server

    served_model_name = args.served_model_name or args.model
    log_dir = output_dir / "vllm_logs"
    config_kwargs = {"max_model_len": args.max_model_len} if args.max_model_len is not None else {}
    if args.vllm_dtype is not None:
        config_kwargs["dtype"] = args.vllm_dtype
    server = VLLMServer(
        model_path_or_id=args.model,
        served_model_name=served_model_name,
        config=VLLMConfig(
            gpu_memory_utilization=args.gpu_memory_utilization,
            log_dir=log_dir,
            port=PORT,
            **config_kwargs,
        ),
    )
    logger.info(f"Context length (max_model_len): {server.config.max_model_len}, weights dtype: {server.config.dtype}")
    checks = Checks(output_dir)

    # VLLMServer.start refuses to start if the port is taken: say why up front
    if server._query_port_status() != VLLMServer.PortStatus.NOT_IN_USE:
        checks.check(f"port {PORT} is free", False, "another process is listening on it; stop it and rerun")
        checks.finish()

    with LogStreamer(log_dir):
        # ======================================================================
        #       Startup
        # ======================================================================
        start = time.time()
        try:
            server.start(timeout=args.startup_timeout)
            started, details = True, ""
        except (TimeoutError, RuntimeError) as error:
            started, details = False, str(error)
        checks.check(
            f"the server is ready within {args.startup_timeout}s",
            started,
            details or f"ready after {time.time() - start:.0f}s",
        )
        server_pid = server.process.pid if server.process is not None else None

        try:
            if started:
                # point the client of `local-` models at the server, like the launcher does
                set_local_vllm_server(server.base_url, server.api_key)
                check_models_endpoint(server.base_url, server.api_key, served_model_name, checks)
                check_query(served_model_name, args.max_tokens, checks)
        finally:
            # ==================================================================
            #       Shutdown
            # ==================================================================
            server.stop(timeout=30)

    if started:
        import psutil

        checks.check(
            "the server process is stopped",
            server_pid is None or not psutil.pid_exists(server_pid),
            f"pid {server_pid}",
        )
        checks.check(f"port {PORT} is released", server._query_port_status() == VLLMServer.PortStatus.NOT_IN_USE)
    logger.info(f"vLLM logs: {log_dir}")
    checks.finish()


def check_models_endpoint(base_url: str, api_key: Optional[str], served_model_name: str, checks: Checks) -> None:
    """Checks that the server lists the model under its served name."""
    try:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        request = urllib.request.Request(f"{base_url}/models", headers=headers)
        with urllib.request.urlopen(request, timeout=30) as response:
            models = [m["id"] for m in json.load(response)["data"]]
        details = f"models: {models}"
    except Exception as error:
        models, details = [], f"{type(error).__name__}: {error}"
    checks.check(f"/v1/models lists '{served_model_name}'", served_model_name in models, details)


def check_query(served_model_name: str, max_tokens: int, checks: Checks) -> None:
    """Queries the server through the same client code as the runner."""
    from shinka.llm.query import query, sample_model_kwargs

    kwargs = sample_model_kwargs(model_names=f"local-{served_model_name}", temperatures=0.0, max_tokens=max_tokens)
    start = time.time()
    result = query(
        msg="Write a Python function `add(a, b)` that returns the sum of its arguments. Reply with code only.",
        system_msg="You are a helpful programming assistant.",
        msg_history=[],
        **kwargs,
    )
    content = getattr(result, "content", None)
    logger.info(f"Reply ({time.time() - start:.1f}s):\n{content}")
    checks.check("the model replies to a query made with the runner's client", bool(content))
    checks.check(
        "the reply is complete",
        result is not None and getattr(result, "incomplete_reason", None) is None,
        f"incomplete_reason={getattr(result, 'incomplete_reason', None)}",
    )


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.error("Component test crashed:\n" + traceback.format_exc())
        sys.exit(EXIT_FAILED)
