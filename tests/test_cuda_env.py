import sys

from shinka.utils.cuda_env import GPU, VLLM_CUDA_BUILDS, CudaReport, _check, _query_packages

A100 = GPU(index=0, name="NVIDIA A100", compute_capability=(8, 0), memory_gib=80)


def checked(**fields) -> CudaReport:
    defaults = dict(driver_version="575.57.08", driver_cuda=(12, 9), gpus=[A100],
                    torch_version="2.9.0+cu128", torch_cuda="12.8",
                    vllm_version="0.13.0", vllm_cuda=(12, 9))
    report = CudaReport(**{**defaults, **fields})
    _check(report)
    return report


def test_compatible_environment():
    report = checked()
    assert report.errors == [] and report.warnings == []
    assert "No problems found" in report.format()


def test_cuda_11_driver_is_an_error():
    report = checked(driver_version="470.256.02", driver_cuda=(11, 4))
    assert len(report.errors) == 1 and "update the NVIDIA driver" in report.errors[0]


def test_older_cuda_12_driver_is_a_warning():
    report = checked(driver_version="550.54.15", driver_cuda=(12, 4))
    assert report.errors == []
    assert len(report.warnings) == 1 and "minor version compatibility" in report.warnings[0]


def test_driver_older_than_vllm_build_is_a_warning():
    report = checked(driver_version="570.86.10", driver_cuda=(12, 8))
    assert report.errors == []
    assert len(report.warnings) == 1
    assert "vLLM was built for CUDA 12.9" in report.warnings[0]
    assert "PyTorch" not in report.warnings[0]


def test_unknown_vllm_build_is_not_checked():
    report = checked(driver_version="570.86.10", driver_cuda=(12, 8), vllm_version="0.99.0", vllm_cuda=None)
    assert report.errors == [] and report.warnings == []


def test_vllm_build_is_looked_up_by_version():
    assert VLLM_CUDA_BUILDS[(0, 13)] == (12, 9)


def test_broken_torch_import_shows_the_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    report = CudaReport()
    _query_packages(report)
    assert any("PyTorch can't be imported" in error and "LD_LIBRARY_PATH" in error for error in report.errors)


def test_cpu_only_torch():
    report = checked(torch_version="2.9.0+cpu", torch_cuda=None)
    assert any("CPU-only" in error for error in report.errors)


def test_old_gpu():
    report = checked(gpus=[GPU(index=0, name="Tesla P100", compute_capability=(6, 0), memory_gib=16)])
    assert any("compute capability 6.0" in error for error in report.errors)


def test_hidden_gpus():
    report = checked(cuda_visible_devices="")
    assert any("CUDA_VISIBLE_DEVICES" in error for error in report.errors)


def test_driver_without_gpus():
    report = checked(gpus=[])
    assert any("doesn't see any GPU" in error for error in report.errors)


def test_foreign_libraries_are_a_warning():
    report = checked(foreign_libraries=["/usr/local/cuda-12.4/lib64"])
    assert report.errors == []
    assert any("LD_LIBRARY_PATH" in warning for warning in report.warnings)
