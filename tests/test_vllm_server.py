import shinka.vllm as vllm_module
from shinka.vllm import VLLMConfig, VLLMServer

FLASHINFER_WARNING = (
    "FlashInfer kernels are disabled: flashinfer-cubin is not installed and nvcc (CUDA_HOME, CUDA_PATH, "
    "PATH or /usr/local/cuda) or ninja (PATH) is missing.\n"
)
NVCC_ERROR = "RuntimeError: Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist\n"


def start_server(tmp_path, monkeypatch) -> dict:
    """Starts a server without running vLLM and returns the environment it was given."""
    calls = []

    class FakePopen:
        def __init__(self, command, **kwargs):
            calls.append(kwargs)
            self.pid = -1

    monkeypatch.setattr(vllm_module.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(vllm_module.atexit, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(vllm_module, "kill_process_tree", lambda *args, **kwargs: None)
    monkeypatch.setattr(VLLMServer, "_query_port_status", lambda self: VLLMServer.PortStatus.NOT_IN_USE)
    monkeypatch.setattr(VLLMServer, "_wait_for_server_to_start", lambda self, timeout: True)
    server = VLLMServer("some/model", None, VLLMConfig(log_dir=tmp_path))
    server.start(timeout=1)
    server.stop()
    return calls[0]["env"]


def test_flashinfer_sampler_is_turned_off_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    monkeypatch.setenv("HF_TOKEN", "kept")
    env = start_server(tmp_path, monkeypatch)
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert env["HF_TOKEN"] == "kept"


def test_flashinfer_sampler_setting_of_the_user_is_kept(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "1")
    env = start_server(tmp_path, monkeypatch)
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "1"


def failure_details(tmp_path, errors: str) -> str:
    (tmp_path / "vllm.err").write_text(errors)
    return VLLMServer("some/model", None, VLLMConfig(log_dir=tmp_path))._failure_details()


def test_missing_nvcc_is_explained(tmp_path):
    details = failure_details(tmp_path, FLASHINFER_WARNING + NVCC_ERROR)
    assert "nvcc" in details and "troubleshooting.md" in details
    assert "tuna_doctor" not in details


def test_flashinfer_warning_alone_is_not_an_error(tmp_path):
    details = failure_details(tmp_path, FLASHINFER_WARNING + "ValueError: something else\n")
    assert details == f" (see the logs in {tmp_path})"


# ==============================================================================
#       Configuration
# ==============================================================================

import socket

import pytest
from omegaconf import OmegaConf


def start_command(tmp_path, monkeypatch, config: VLLMConfig, log_subdir=None) -> dict:
    """Starts a server without running vLLM and returns the arguments it was started with."""
    calls = []

    class FakePopen:
        def __init__(self, command, **kwargs):
            calls.append({"command": command, **kwargs})
            self.pid = -1

    monkeypatch.setattr(vllm_module.subprocess, "Popen", FakePopen)
    monkeypatch.setattr(vllm_module.atexit, "register", lambda *args, **kwargs: None)
    monkeypatch.setattr(vllm_module, "kill_process_tree", lambda *args, **kwargs: None)
    monkeypatch.setattr(VLLMServer, "_query_port_status", lambda self: VLLMServer.PortStatus.NOT_IN_USE)
    monkeypatch.setattr(VLLMServer, "_wait_for_server_to_start", lambda self, timeout: True)
    server = VLLMServer("some/model", None, config, log_subdir=log_subdir)
    server.start(timeout=1)
    server.stop()
    return {**calls[0], "server": server}


def flag_value(command, flag):
    return command[command.index(flag) + 1]


def test_extra_args_become_flags():
    config = VLLMConfig(extra_args={
        "enable-prefix-caching": False,
        "disable_log_stats": True,
        "max-num-batched-tokens": 8192,
        "kv-cache-dtype": None,
        "allowed-local-media-path": ["a", "b"],
        "compilation-config": {"level": 3},
    })
    args = config.to_cli_args()
    assert "--no-enable-prefix-caching" in args
    assert "--disable-log-stats" in args
    assert flag_value(args, "--max-num-batched-tokens") == "8192"
    assert "--kv-cache-dtype" not in args
    assert args[args.index("--allowed-local-media-path") + 1:][:2] == ["a", "b"]
    assert flag_value(args, "--compilation-config") == '{"level": 3}'


def test_dict_config_from_hydra_becomes_plain_dicts():
    node = OmegaConf.create({"extra_args": {"compilation-config": {"sizes": [1, 2]}}, "env": {"A": 1}})
    config = VLLMConfig(extra_args=node.extra_args, env=node.env)
    assert type(config.extra_args) is dict and type(config.extra_args["compilation-config"]) is dict
    assert type(config.extra_args["compilation-config"]["sizes"]) is list
    assert config.env == {"A": 1}


@pytest.mark.parametrize("name", ["port", "--host", "served_model_name", "api-key", "seed", "no-trust-remote-code"])
def test_extra_args_cannot_set_flags_owned_elsewhere(name):
    with pytest.raises(ValueError, match="extra_args can't set"):
        VLLMConfig(extra_args={name: 1})


@pytest.mark.parametrize("port", [0, 70000, "8000", True])
def test_invalid_port_is_refused(port):
    with pytest.raises(ValueError, match="port"):
        VLLMConfig(port=port)


def test_new_fields_become_flags():
    args = VLLMConfig(seed=7, generation_config="vllm", max_num_seqs=64, enforce_eager=True).to_cli_args()
    assert flag_value(args, "--seed") == "7"
    assert flag_value(args, "--generation-config") == "vllm"
    assert flag_value(args, "--max-num-seqs") == "64"
    assert "--enforce-eager" in args


def test_unset_fields_are_left_to_vllm():
    args = VLLMConfig().to_cli_args()
    for flag in ("--gpu-memory-utilization", "--seed", "--generation-config", "--max-num-seqs", "--enforce-eager"):
        assert flag not in args


# ==============================================================================
#       Environment and API key
# ==============================================================================

def test_env_of_config_takes_precedence(tmp_path, monkeypatch):
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setenv("SOME_SETTING", "shell")
    call = start_command(tmp_path, monkeypatch, VLLMConfig(env={"VLLM_USE_FLASHINFER_SAMPLER": True, "SOME_SETTING": "config"}))
    assert call["env"]["VLLM_USE_FLASHINFER_SAMPLER"] == "1"
    assert call["env"]["SOME_SETTING"] == "config"


@pytest.mark.parametrize("name", ["VLLM_API_KEY", "MY_VLLM_KEY"])
def test_env_cannot_set_the_api_key(name):
    with pytest.raises(ValueError, match="API key in the configuration"):
        VLLMConfig(api_key_env_name="MY_VLLM_KEY", env={name: "secret"})


def test_the_api_key_is_not_a_setting():
    with pytest.raises(TypeError):
        VLLMConfig(api_key="secret")


def test_api_key_from_the_environment(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("VLLM_API_KEY", "from-env")
    caplog.set_level("INFO")
    call = start_command(tmp_path, monkeypatch, VLLMConfig())
    assert call["env"]["VLLM_API_KEY"] == "from-env"
    assert call["server"].api_key == "from-env"
    assert "from-env" not in " ".join(call["command"]) and "from-env" not in caplog.text


def test_api_key_from_another_environment_variable(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_VLLM_KEY", "mine")
    # vLLM reads VLLM_API_KEY: the server must require the key the clients send
    monkeypatch.setenv("VLLM_API_KEY", "other")
    call = start_command(tmp_path, monkeypatch, VLLMConfig(api_key_env_name="MY_VLLM_KEY"))
    assert call["env"]["VLLM_API_KEY"] == "mine"
    assert call["server"].api_key == "mine"


def test_no_api_key_when_its_variable_is_unset(tmp_path, monkeypatch):
    monkeypatch.delenv("MY_VLLM_KEY", raising=False)
    monkeypatch.setenv("VLLM_API_KEY", "other")
    call = start_command(tmp_path, monkeypatch, VLLMConfig(api_key_env_name="MY_VLLM_KEY"))
    assert call["server"].api_key is None
    assert "VLLM_API_KEY" not in call["env"]


def test_logged_command_shows_the_values_of_the_configuration_only(tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("SHELL_SECRET", "hidden")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    monkeypatch.delenv("VLLM_USE_FLASHINFER_SAMPLER", raising=False)
    caplog.set_level("INFO")
    start_command(tmp_path, monkeypatch, VLLMConfig(
        env={"SOME_SETTING": "config"}, env_values_to_log=["CUDA_VISIBLE_DEVICES"],
    ))
    [line] = [record.getMessage() for record in caplog.records if "Starting vLLM server" in record.getMessage()]
    # the defaults and the configuration, with their values
    assert "VLLM_USE_FLASHINFER_SAMPLER=0" in line and "SOME_SETTING=config" in line
    # the environment TunaEvolve runs in: by name, unless its value may be logged
    assert " SHELL_SECRET " in line and "hidden" not in line
    assert "CUDA_VISIBLE_DEVICES=0,1" in line


@pytest.mark.parametrize("name", ["VLLM_API_KEY", "MY_VLLM_KEY"])
def test_the_api_key_is_never_logged(name):
    with pytest.raises(ValueError, match="API key"):
        VLLMConfig(api_key_env_name="MY_VLLM_KEY", env_values_to_log=[name])


# ==============================================================================
#       Host, port and logs
# ==============================================================================

def test_host_and_port_are_passed(tmp_path, monkeypatch):
    call = start_command(tmp_path, monkeypatch, VLLMConfig(host="0.0.0.0", port=8123))
    assert flag_value(call["command"], "--host") == "0.0.0.0"
    assert flag_value(call["command"], "--port") == "8123"
    # clients on this machine can't connect to 0.0.0.0
    assert call["server"].base_url == "http://127.0.0.1:8123/v1"


def test_automatic_port_is_chosen_at_start(tmp_path, monkeypatch):
    call = start_command(tmp_path, monkeypatch, VLLMConfig(port="auto"))
    port = int(flag_value(call["command"], "--port"))
    assert 1 <= port <= 65535
    assert call["server"].base_url == f"http://127.0.0.1:{port}/v1"


def test_port_used_by_another_process_is_an_error(tmp_path, monkeypatch):
    monkeypatch.setattr(VLLMServer, "_query_port_status", lambda self: VLLMServer.PortStatus.IN_USE_BY_OTHER_PROCESS)
    with pytest.raises(RuntimeError, match="another process is listening"):
        VLLMServer("some/model", None, VLLMConfig()).start(timeout=1)


@pytest.mark.parametrize("server_host", ["127.0.0.1", "0.0.0.0"])
def test_port_status_sees_listening_sockets(server_host):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        sock.listen()
        port = sock.getsockname()[1]
        server = VLLMServer("some/model", None, VLLMConfig(host=server_host, port=port))
        assert server._query_port_status() == VLLMServer.PortStatus.IN_USE_BY_OTHER_PROCESS
    assert server._query_port_status() == VLLMServer.PortStatus.NOT_IN_USE


def test_logs_go_to_the_subfolder(tmp_path, monkeypatch):
    call = start_command(tmp_path, monkeypatch, VLLMConfig(log_dir=tmp_path), log_subdir="period_1")
    assert (tmp_path / "period_1" / "vllm.err").exists()
    assert "period_1" in call["server"]._failure_details()
