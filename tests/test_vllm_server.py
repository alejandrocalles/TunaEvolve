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
