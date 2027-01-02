import time
import os
import sys
import json
import socket
import logging
import subprocess
import atexit
import signal
import enum
import pathlib
import dataclasses
from typing import Any, Dict, List, Optional, IO, Literal, Mapping, Set

import psutil
from omegaconf import Container, OmegaConf

logger = logging.getLogger(__name__)

# Messages in vLLM's logs that point at the CUDA environment rather than at the model or config
CUDA_ERROR_SIGNATURES = (
    "driver version is insufficient",
    "NVIDIA driver on your system is too old",
    "unsupported toolchain",
    "no kernel image is available",
    "CUDA_ERROR_UNSUPPORTED_PTX_VERSION",
    "Found no NVIDIA driver",
    "Driver/library version mismatch",
    "libcudart.so",
)
# Messages in vLLM's logs from a kernel compiled at runtime without a CUDA toolkit
NVCC_ERROR_SIGNATURES = (
    "Could not find nvcc",
)

# Environment of the vLLM server, unless already set.
VLLM_ENV_DEFAULTS = {
    # vLLM 0.32 samples with FlashInfer by default,
    # whose kernel is compiled at startup with nvcc: it
    # fails without a CUDA toolkit
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
}

# The environment variable vLLM reads its API key from. The key is passed this
# way rather than with `--api-key`, so that it isn't in the logged command or
# in the process list
API_KEY_ENV_VAR = "VLLM_API_KEY"

# Flags of `vllm serve` that `VLLMServer` sets itself, from the arguments it
# was given or because the client depends on them
RESERVED_FLAGS = {
    "model": "the model is given to VLLMServer",
    "served-model-name": "the served model name is given to VLLMServer",
    "host": "set `host` instead",
    "port": "set `port` instead",
    "api-key": "put the key in the environment (e.g. `.env`) under the name `api_key_env_name`",
    "uds": "the client connects to `host` and `port`",
}

# Flags of `vllm serve` that are fields of `VLLMConfig`
FIELD_FLAGS = {
    "gpu-memory-utilization": "gpu_memory_utilization",
    "tensor-parallel-size": "tensor_parallel_size",
    "pipeline-parallel-size": "pipeline_parallel_size",
    "dtype": "dtype",
    "trust-remote-code": "trust_remote_code",
    "max-model-len": "max_model_len",
    "seed": "seed",
    "generation-config": "generation_config",
    "max-num-seqs": "max_num_seqs",
    "enforce-eager": "enforce_eager",
}


@dataclasses.dataclass
class VLLMConfig:
    """How the local model is served with vLLM.

    Attributes:
        host:
            The address the server listens on. The default only accepts
            connections from this machine; "0.0.0.0" accepts them from any
            machine that can reach it.
        port:
            The port the server listens on, or "auto" to pick a free one each
            time the server starts.
        api_key_env_name:
            The environment variable (e.g. set in `.env`) that holds the key
            the server requires from clients. Without it, the server requires
            none. The key is never part of the configuration, which is printed
            and saved with the run.
        gpu_memory_utilization:
            The fraction of GPU memory vLLM may use (0.92 in vLLM 0.32 if unset).
        tensor_parallel_size:
            The number of GPUs the model is split across.
        pipeline_parallel_size:
            The number of pipeline stages (e.g. nodes) the model is split across.
        dtype:
            The dtype of the model's weights and activations.
        trust_remote_code:
            Whether to run code from the model's repository.
        max_model_len:
            The maximum context (prompt and reply), in tokens or in vLLM's
            format, e.g. 8K.
        seed:
            The random seed of sampling (0 in vLLM 0.32 if unset).
        generation_config:
            Where vLLM takes default sampling parameters from: "auto" (the
            model's `generation_config.json`, vLLM's default), "vllm" (vLLM's
            own defaults), or a folder containing a `generation_config.json`.
            Parameters sent with a request take precedence over both.
        max_num_seqs:
            The maximum number of requests vLLM processes at once.
        enforce_eager:
            Run the model without CUDA graphs: the server starts faster, and
            generation is slower.
        extra_args:
            Other flags of `vllm serve`, by name without the leading dashes,
            e.g. `{"enable-prefix-caching": False, "max-num-batched-tokens": 8192}`.
            `True` passes the flag alone and `False` passes its `--no-` form;
            `None` leaves the flag out; a list passes its items after the flag,
            and a dict passes it as JSON (e.g. for `compilation-config`).
        env:
            Environment variables of the server, e.g. `{"VLLM_USE_FLASHINFER_SAMPLER": 1}`.
            They take precedence over the environment TunaEvolve runs in.
            `True` and `False` are passed as "1" and "0". They are logged
            with the server's command: never put secrets here.
        env_values_to_log:
            The variables of the environment TunaEvolve runs in whose values
            are logged with the server's command, e.g. `["CUDA_VISIBLE_DEVICES"]`.
            Only the names of the others are logged, since they may hold
            secrets.
        log_dir:
            The folder the server's output is written to, as `vllm.out` and
            `vllm.err`. If unset, the output is discarded.
        default_startup_timeout:
            How long to wait for the server to be ready, in seconds, when it is
            started with `with`.
    """
    host: str = "127.0.0.1"
    port: int | Literal["auto"] = 8000
    api_key_env_name: str = API_KEY_ENV_VAR
    gpu_memory_utilization: Optional[float] = None
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1
    dtype: Literal['auto', 'bfloat16', 'float', 'float16', 'float32', 'half'] = "auto"
    trust_remote_code: bool = False
    max_model_len: int | str = "8K"
    seed: Optional[int] = None
    generation_config: Optional[str] = None
    max_num_seqs: Optional[int] = None
    enforce_eager: bool = False
    extra_args: Dict[str, Any] = dataclasses.field(default_factory=dict)
    env: Dict[str, Any] = dataclasses.field(default_factory=dict)
    env_values_to_log: List[str] = dataclasses.field(default_factory=list)
    log_dir: Optional[pathlib.Path] = None
    default_startup_timeout: int = 300

    def __post_init__(self):
        if isinstance(self.log_dir, str):
            self.log_dir = pathlib.Path(self.log_dir)

        if self.port != "auto" and (
            isinstance(self.port, bool) or not isinstance(self.port, int) or not 1 <= self.port <= 65535
        ):
            raise ValueError(f"port must be a port number (1-65535) or 'auto', got {self.port!r}")

        # Hydra passes the dicts of a config without `_target_` as DictConfig,
        # and lists as ListConfig: make them, and what they contain, plain
        self.extra_args = _plain_dict(self.extra_args, "extra_args")
        self.env = {str(name): value for name, value in _plain_dict(self.env, "env").items()}

        for name in self.extra_args:
            flag = _flag_name(name)
            # the `--no-` form of a boolean flag is the same flag
            base_flag = flag.removeprefix("no-")
            for owned in (flag, base_flag):
                if owned in RESERVED_FLAGS:
                    raise ValueError(f"extra_args can't set --{owned}: {RESERVED_FLAGS[owned]}")
                if owned in FIELD_FLAGS:
                    raise ValueError(f"extra_args can't set --{owned}: set `{FIELD_FLAGS[owned]}` instead")

        if not isinstance(self.api_key_env_name, str) or not self.api_key_env_name:
            raise ValueError(f"api_key_env_name must be the name of an environment variable, got {self.api_key_env_name!r}")
        key_names = {API_KEY_ENV_VAR, self.api_key_env_name}
        if in_env := sorted(key_names & set(self.env)):
            raise ValueError(
                f"env can't set {', '.join(in_env)}: it would put the API key in the configuration. "
                f"Put the key in the environment (e.g. `.env`) under the name `api_key_env_name`"
            )

        if isinstance(self.env_values_to_log, Container):
            self.env_values_to_log = OmegaConf.to_container(self.env_values_to_log, resolve=True)
        if isinstance(self.env_values_to_log, str) or not isinstance(self.env_values_to_log, (list, tuple)):
            raise ValueError(f"env_values_to_log must be a list of names, got {self.env_values_to_log!r}")
        self.env_values_to_log = [str(name) for name in self.env_values_to_log]
        if key_logged := sorted(key_names & set(self.env_values_to_log)):
            raise ValueError(f"env_values_to_log can't hold {', '.join(key_logged)}: its value is the server's API key")

    def to_cli_args(self) -> List[str]:
        """The flags of `vllm serve` set by this configuration, except the ones
        that depend on the server: host, port and API key."""
        args = [
            "--tensor-parallel-size", f"{self.tensor_parallel_size}",
            "--pipeline-parallel-size", f"{self.pipeline_parallel_size}",
            "--trust-remote-code" if self.trust_remote_code else "--no-trust-remote-code",
            "--max-model-len", f"{self.max_model_len}",
            "--dtype", self.dtype,
        ]
        optional_args = {
            "--gpu-memory-utilization": self.gpu_memory_utilization,
            "--seed": self.seed,
            "--generation-config": self.generation_config,
            "--max-num-seqs": self.max_num_seqs,
        }
        for flag, value in optional_args.items():
            if value is not None:
                args += [flag, f"{value}"]
        if self.enforce_eager:
            args.append("--enforce-eager")
        for name, value in self.extra_args.items():
            args += _flag_args(_flag_name(name), value)
        return args

    def env_values(self) -> Dict[str, str]:
        """`env`, with its values as strings."""
        return {name: _env_value(value) for name, value in self.env.items()}


def _plain_dict(value: Any, field_name: str) -> Dict[Any, Any]:
    """`value` as a plain dict: it may be None, a dict or a DictConfig."""
    if value is None:
        return {}
    if isinstance(value, Container):
        value = OmegaConf.to_container(value, resolve=True)
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping, got {type(value).__name__}")
    return dict(value)


def _flag_name(name: str) -> str:
    """The name of a flag of `vllm serve` without its leading dashes, e.g. `max-num-seqs` for `max_num_seqs`."""
    return str(name).lstrip("-").replace("_", "-")


def _flag_args(flag: str, value: Any) -> List[str]:
    """The arguments of `vllm serve` that set `--flag` to `value`."""
    if value is None:
        return []
    if isinstance(value, bool):
        return [f"--{flag}" if value else f"--no-{flag}"]
    if isinstance(value, (list, tuple)):
        if not value:
            return []
        return [f"--{flag}", *(_flag_value(item) for item in value)]
    return [f"--{flag}", _flag_value(value)]


def _flag_value(value: Any) -> str:
    if isinstance(value, (dict, list)):
        return json.dumps(value)
    return f"{value}"


def _env_value(value: Any) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    return f"{value}"


def _is_wildcard(host: str) -> bool:
    return host in ("", "0.0.0.0", "::")


def _host_ips(host: str) -> Set[str]:
    """The IP addresses `host` resolves to."""
    if _is_wildcard(host):
        return {host}
    try:
        return {info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)}
    except socket.gaierror:
        return {host}


class VLLMServer:
    class PortStatus(enum.Enum):
        IN_USE_BY_OTHER_PROCESS = 0
        IN_USE_BY_THIS_VLLM_PROCESS = 1
        NOT_IN_USE = 2

    def __init__(
        self,
        model_path_or_id: str,
        served_model_name: Optional[str],
        config: VLLMConfig,
        log_subdir: Optional[str] = None,
    ):
        """
        Args:
            model_path_or_id:
                The folder of the model's weights, or its Hugging Face id.
            served_model_name:
                The name clients request the model by; the model path or id if unset.
            config:
                How the model is served.
            log_subdir:
                A folder inside `config.log_dir` to write the logs to, e.g. one
                per training period so that they aren't overwritten.
        """
        # vLLM
        self.model_path_or_id = model_path_or_id
        self.served_model_name = served_model_name or model_path_or_id
        self.config = config
        self.host = config.host
        # chosen when the server starts if the port is "auto"
        self.port: Optional[int] = None if config.port == "auto" else config.port
        self.log_dir: Optional[pathlib.Path] = (
            config.log_dir / log_subdir if config.log_dir is not None and log_subdir else config.log_dir
        )

        # handles
        self.process: Optional[subprocess.Popen] = None
        self._stdout_file: Optional[IO] = None
        self._stderr_file: Optional[IO] = None

    def __enter__(self):
        self.start(timeout=self.config.default_startup_timeout)
        return self

    def __exit__(self, exit_type, exit_value, exit_traceback):
        self.stop(timeout=30)

    def start(self, timeout: int) -> None:
        """Start this server.

        Raises:
            RuntimeError:
                If another process listens on the port, or the server exits
                before it is ready.
            TimeoutError:
                If the server isn't ready within `timeout` seconds.
        """
        if self.config.port == "auto" and self.process is None:
            self.port = self._find_free_port()

        # handle cases where the port is already in use
        match self._query_port_status():
            case VLLMServer.PortStatus.IN_USE_BY_THIS_VLLM_PROCESS:
                logger.warning(
                    f"attempted to start vLLM server at {self.address}, but port is already in use "
                    f"by this server."
                )
                return None
            case VLLMServer.PortStatus.IN_USE_BY_OTHER_PROCESS:
                # the client would query whatever listens there, e.g. a vLLM
                # server left over from an earlier run serving another model
                raise RuntimeError(
                    f"Can't start the vLLM server at {self.address}: another process is listening on port "
                    f"{self.port}. Stop it, or set a different `port` in the vLLM configuration (or 'auto')"
                )

        # otherwise we can launch the server
        command = [
            sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", self.model_path_or_id,
            "--served-model-name", self.served_model_name,
            "--port", f"{self.port}",
            "--host", self.host,
            *self.config.to_cli_args(),
        ]

        if self.log_dir is not None:
            # ensure the log directory exists
            self.log_dir.mkdir(parents=True, exist_ok=True)

            self._stdout_file = open(self.log_dir / "vllm.out", "w", buffering=1)
            self._stderr_file = open(self.log_dir / "vllm.err", "w", buffering=1)

        env_defaults = {name: value for name, value in VLLM_ENV_DEFAULTS.items() if name not in os.environ}
        config_env = self.config.env_values()
        env = {**env_defaults, **os.environ, **config_env}
        # the server requires exactly the key the clients send: none if there
        # is none, even if VLLM_API_KEY is set under another `api_key_env_name`
        env.pop(API_KEY_ENV_VAR, None)
        api_key = self.api_key
        if api_key is not None:
            env[API_KEY_ENV_VAR] = api_key
        logger.info(f"Starting vLLM server: '{self._logged_command(command, env_defaults, config_env)}'")
        if api_key is not None:
            logger.info(f"The vLLM server requires the API key in {self.config.api_key_env_name}")

        atexit.register(self.stop)
        self.process = subprocess.Popen(
            command,
            stdout=self._stdout_file or subprocess.DEVNULL,
            stderr=self._stderr_file or subprocess.DEVNULL,
            text=True,
            env=env,
        )

        logger.info(f"Waiting for vLLM server to start at {self.address}...")

        if not self._wait_for_server_to_start(timeout=timeout):
            logger.error("Timeout waiting for vLLM server to start, exiting...")
            self.stop(timeout=30)
            raise TimeoutError(f"vLLM server failed to start in {timeout}s{self._failure_details()}")

        logger.info(f"vLLM server started successfully at {self.address}")


    def stop(self, timeout: Optional[int] = 30) -> None:
        """Stop this server."""
        for file_handle in [self._stdout_file, self._stderr_file]:
            if file_handle is not None and not file_handle.closed:
                file_handle.close()
        if self.process is None:
            return
        logger.info(f"Stopping vLLM server at {self.address}...")
        kill_process_tree(pid=self.process.pid, include_parent=True, timeout=timeout)
        self.process = None

    def _find_free_port(self) -> int:
        """A port that no process listens on at `host`, chosen by the OS."""
        family = socket.AF_INET6 if ":" in self.host else socket.AF_INET
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.bind((self.host, 0))
            return sock.getsockname()[1]

    def _query_port_status(self) -> PortStatus:
        host_ips = _host_ips(self.host)
        connections = [
            c for c in psutil.net_connections(kind="tcp")
            if c.status == psutil.CONN_LISTEN
            and c.laddr
            and c.laddr.port == self.port
            # a server listening on all addresses also takes the port of each one
            and (_is_wildcard(self.host) or _is_wildcard(c.laddr.ip) or c.laddr.ip in host_ips)
        ]
        if not connections:
            return VLLMServer.PortStatus.NOT_IN_USE
        if any(self._is_this_server_process(c.pid) for c in connections):
            return VLLMServer.PortStatus.IN_USE_BY_THIS_VLLM_PROCESS
        return VLLMServer.PortStatus.IN_USE_BY_OTHER_PROCESS

    def _is_this_server_process(self, pid: Optional[int]) -> bool:
        """Whether `pid` is the server process or one of its descendants."""
        if self.process is None or pid is None:
            return False
        if pid == self.process.pid:
            return True
        try:
            children = psutil.Process(self.process.pid).children(recursive=True)
        except psutil.NoSuchProcess:
            return False
        return any(child.pid == pid for child in children)

    def _wait_for_server_to_start(self, timeout: int) -> bool:
        """Wait for server to start using the port.

        vLLM only starts listening once the model is loaded and the server is
        ready to accept requests.

        Returns:
            `True` if the server started successfully, `False` otherwise.

        Raises:
            RuntimeError: if the server process exits before it is ready.
        """
        start_time = time.time()
        while time.time() - start_time < timeout:
            return_code = self.process.poll() if self.process is not None else None
            if return_code is not None:
                self.stop(timeout=30)
                raise RuntimeError(
                    f"vLLM server exited with code {return_code} before it was ready{self._failure_details()}"
                )
            if self._query_port_status() == VLLMServer.PortStatus.IN_USE_BY_THIS_VLLM_PROCESS:
                return True
            time.sleep(1)
        return False

    def _failure_details(self) -> str:
        """Where the logs are and, if they show a CUDA or nvcc problem, a hint on how to fix it."""
        if self.log_dir is None:
            return ""
        details = f" (see the logs in {self.log_dir})"
        try:
            errors = (self.log_dir / "vllm.err").read_text(errors="replace")
        except OSError:
            return details
        if any(signature in errors for signature in CUDA_ERROR_SIGNATURES):
            details += (
                ". The logs show a CUDA error: run `uv run tuna_doctor` to check the NVIDIA driver and GPUs, "
                "and see docs/tuna-evolve/troubleshooting.md"
            )
        elif any(signature in errors for signature in NVCC_ERROR_SIGNATURES):
            details += (
                ". The logs show that vLLM tried to compile a kernel with nvcc, which needs a CUDA toolkit: "
                "see docs/tuna-evolve/troubleshooting.md"
            )
        return details

    def _logged_command(self, command: List[str], env_defaults: Dict[str, str], config_env: Dict[str, str]) -> str:
        """The server's command as it is logged: preceded by the variables of
        the configuration and the defaults, with their values, and by those of
        the environment TunaEvolve runs in, by name only unless they are in
        `env_values_to_log`."""
        set_here = {**env_defaults, **config_env}
        inherited = sorted(name for name in os.environ if name not in set_here)
        loggable = set(self.config.env_values_to_log)
        parts = [f"{name}={value}" for name, value in set_here.items()]
        parts += [f"{name}={os.environ[name]}" if name in loggable else name for name in inherited]
        return " ".join([*parts, *command])

    @property
    def api_key(self) -> Optional[str]:
        """The key the server requires from clients, if any: the value of the
        environment variable `api_key_env_name`."""
        return os.environ.get(self.config.api_key_env_name) or None

    @property
    def address(self) -> str:
        """The address the server listens on."""
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{self.port}"

    @property
    def base_url(self) -> str:
        """The URL of the server's OpenAI-compatible API, for clients on this machine."""
        host = {"": "127.0.0.1", "0.0.0.0": "127.0.0.1", "::": "::1"}.get(self.host, self.host)
        host = f"[{host}]" if ":" in host else host
        return f"http://{host}:{self.port}/v1"

def kill_process_tree(
    pid: int,
    include_parent: bool = False,
    timeout: Optional[int] = None
) -> None:
    """Recursively kills all the children of the given pid."""
    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return
    children = parent.children(recursive=True)
    for child in children:
        child.send_signal(signal.SIGTERM)
    if include_parent:
        parent.send_signal(signal.SIGTERM)

    _, alive = psutil.wait_procs(children + ([parent] if parent else []), timeout=timeout)
    for process in alive:
        process.send_signal(signal.SIGKILL)


def main():
    import argparse
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
    )
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
    )
    parser.add_argument(
        "--host",
        type=str,
        default=VLLMConfig.host,
    )
    parser.add_argument(
        "-p",
        "--port",
        type=lambda value: value if value == "auto" else int(value),
        default=VLLMConfig.port,
        help="a port number, or 'auto' to pick a free one",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=None,
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default=None
    )
    args = parser.parse_args()

    config = VLLMConfig(
        host=args.host,
        port=args.port,
        gpu_memory_utilization=args.gpu_memory_utilization,
        log_dir=args.log_dir,
    )

    vllm_server = VLLMServer(
        model_path_or_id=args.model,
        served_model_name=args.model,
        config=config,
    )

    with vllm_server:
        logger.info(f"Press Ctrl+C to stop the vLLM server (API at {vllm_server.base_url})")
        try:
            while True:
                time.sleep(86400)
        except KeyboardInterrupt:
            logger.info("vLLM server stopped manually. Exiting...")

if __name__=="__main__":
    main()
