"""Diagnose the CUDA environment: NVIDIA driver, GPUs, and the CUDA build of PyTorch.

Run `uv run tuna_doctor` to print a report. `main.py` runs the same checks at
startup and stops with the report if the environment can't work.

Only NVML (the driver's management library) is used to query the GPUs, so the
checks don't create a CUDA context in the calling process.
"""

import dataclasses
import importlib.metadata
import os
import re
import sys
from pathlib import Path
from typing import List, Optional, Tuple

TROUBLESHOOTING = "docs/tuna-evolve/troubleshooting.md"

# Every CUDA 12.x build runs on a driver >= 525.60.13 (CUDA 12.0) thanks to
# CUDA minor version compatibility, which doesn't extend across major versions.
MIN_DRIVER_CUDA = (12, 0)
# Oldest driver for each CUDA major version, for the error messages.
MIN_DRIVER_VERSIONS = {12: "525.60.13", 13: "580.65.06"}
# CUDA version that vLLM wheels without a local version label (those on PyPI)
# are compiled with, per vLLM minor version. Wheels from wheels.vllm.ai carry it
# in their version (e.g. 0.32.0+cu129, which the project installs). PyTorch
# reports its own (torch.version.cuda), but vLLM doesn't, and its kernels can
# need a newer driver than PyTorch's. Versions not listed here are not checked.
VLLM_CUDA_BUILDS = {
    (0, 13): (12, 9),
    (0, 32): (13, 0),
}
# Oldest GPU architecture that the PyTorch CUDA 12.9 build has kernels for
# (Turing): its x86_64 wheels are built for 7.5, 8.0, 8.6, 9.0, 10.0 and 12.0.
MIN_COMPUTE_CAPABILITY = (7, 5)
# CUDA libraries that the pip packages bring themselves. A copy of them on
# LD_LIBRARY_PATH (e.g. from `module load cuda`) can be loaded instead.
BUNDLED_LIBRARIES = ("libcudart.so", "libcublas.so", "libcudnn.so", "libnccl.so")


@dataclasses.dataclass
class GPU:
    index: int
    name: str
    compute_capability: Tuple[int, int]
    memory_gib: float


@dataclasses.dataclass
class CudaReport:
    driver_version: Optional[str] = None
    driver_cuda: Optional[Tuple[int, int]] = None
    gpus: List[GPU] = dataclasses.field(default_factory=list)
    torch_version: Optional[str] = None
    torch_cuda: Optional[str] = None
    vllm_version: Optional[str] = None
    vllm_cuda: Optional[Tuple[int, int]] = None
    cuda_visible_devices: Optional[str] = None
    foreign_libraries: List[str] = dataclasses.field(default_factory=list)
    errors: List[str] = dataclasses.field(default_factory=list)
    warnings: List[str] = dataclasses.field(default_factory=list)

    def format(self) -> str:
        def show(value) -> str:
            return "not found" if value is None else str(value)

        driver = show(self.driver_version)
        if self.driver_cuda is not None:
            driver += f" (supports CUDA up to {'.'.join(map(str, self.driver_cuda))})"
        lines = [
            "CUDA environment",
            f"  NVIDIA driver:         {driver}",
            f"  PyTorch:               {show(self.torch_version)} (built for CUDA {show(self.torch_cuda)})",
            f"  vLLM:                  {show(self.vllm_version)} (built for CUDA "
            f"{'unknown' if self.vllm_cuda is None else '.'.join(map(str, self.vllm_cuda))})",
            f"  CUDA_VISIBLE_DEVICES:  {'not set' if self.cuda_visible_devices is None else repr(self.cuda_visible_devices)}",
            f"  GPUs:                  {len(self.gpus)}",
        ]
        for gpu in self.gpus:
            major, minor = gpu.compute_capability
            lines.append(f"    [{gpu.index}] {gpu.name}, compute capability {major}.{minor}, {gpu.memory_gib:.0f} GiB")
        lines += [f"  ERROR: {message}" for message in self.errors]
        lines += [f"  WARNING: {message}" for message in self.warnings]
        if self.errors or self.warnings:
            lines.append(f"  See {TROUBLESHOOTING} for how to fix these issues.")
        else:
            lines.append("  No problems found.")
        return "\n".join(lines)


def diagnose() -> CudaReport:
    """Collect information about the CUDA environment and check that it can work."""
    report = CudaReport(cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    _query_nvml(report)
    _query_packages(report)
    _check(report)
    return report


def _query_nvml(report: CudaReport) -> None:
    try:
        import pynvml
    except ImportError:
        report.errors.append("the `pynvml` module (package `nvidia-ml-py`) is missing; run `uv sync`")
        return

    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError as error:
        message = str(error)
        if "mismatch" in message.lower():
            report.errors.append(
                f"NVML: {message}. The NVIDIA driver was probably updated without a reboot; reboot the machine"
            )
        else:
            report.errors.append(f"NVML: {message}. Is an NVIDIA GPU with its driver installed on this machine?")
        return

    try:
        driver_version = pynvml.nvmlSystemGetDriverVersion()
        report.driver_version = driver_version.decode() if isinstance(driver_version, bytes) else driver_version
        cuda_version = pynvml.nvmlSystemGetCudaDriverVersion()
        report.driver_cuda = (cuda_version // 1000, (cuda_version % 1000) // 10)
        for index in range(pynvml.nvmlDeviceGetCount()):
            handle = pynvml.nvmlDeviceGetHandleByIndex(index)
            name = pynvml.nvmlDeviceGetName(handle)
            report.gpus.append(GPU(
                index=index,
                name=name.decode() if isinstance(name, bytes) else name,
                compute_capability=tuple(pynvml.nvmlDeviceGetCudaComputeCapability(handle)),
                memory_gib=pynvml.nvmlDeviceGetMemoryInfo(handle).total / 2**30,
            ))
    except pynvml.NVMLError as error:
        report.errors.append(f"NVML: {error}")
    finally:
        pynvml.nvmlShutdown()


def _query_packages(report: CudaReport) -> None:
    try:
        import torch

        report.torch_version = torch.__version__
        report.torch_cuda = torch.version.cuda
    except (ImportError, OSError) as error:
        report.errors.append(
            f"PyTorch can't be imported ({error}). If it's missing, run `uv sync`; if the error mentions a "
            f"CUDA library (libcudart, libcublas, libcudnn, libnccl, undefined symbol), check LD_LIBRARY_PATH"
        )
    try:
        report.vllm_version = importlib.metadata.version("vllm")
        report.vllm_cuda = _vllm_cuda(report.vllm_version)
    except importlib.metadata.PackageNotFoundError:
        report.errors.append("vLLM is not installed; run `uv sync`")

    for directory in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep):
        if not directory or sys.prefix in directory:
            continue
        path = Path(directory)
        if path.is_dir() and any(any(path.glob(f"{library}*")) for library in BUNDLED_LIBRARIES):
            report.foreign_libraries.append(directory)


def _check(report: CudaReport) -> None:
    if report.torch_version is not None and report.torch_cuda is None:
        report.errors.append(
            f"PyTorch {report.torch_version} is a CPU-only build; run `uv sync` to install the CUDA build"
        )

    if report.driver_cuda is not None:
        driver_cuda = ".".join(map(str, report.driver_cuda))
        if report.driver_cuda < MIN_DRIVER_CUDA:
            report.errors.append(
                f"the NVIDIA driver {report.driver_version} only supports CUDA up to {driver_cuda}, "
                f"but TunaEvolve needs a driver that supports CUDA 12 (version 525.60.13 or newer); "
                f"update the NVIDIA driver"
            )
        else:
            builds = []
            if report.torch_cuda is not None:
                builds.append(("PyTorch", _parse_version(report.torch_cuda)))
            if report.vllm_cuda is not None:
                builds.append(("vLLM", report.vllm_cuda))
            # minor version compatibility doesn't cover a newer major version
            newer_major = [
                f"{name} was built for CUDA {'.'.join(map(str, cuda))}"
                for name, cuda in builds if report.driver_cuda[0] < cuda[0]
            ]
            newer = [
                f"{name} was built for CUDA {'.'.join(map(str, cuda))}"
                for name, cuda in builds if report.driver_cuda[0] == cuda[0] and report.driver_cuda < cuda
            ]
            if newer_major:
                majors = sorted({cuda[0] for _, cuda in builds if report.driver_cuda[0] < cuda[0]})
                drivers = ", ".join(f"{MIN_DRIVER_VERSIONS.get(major, 'a newer driver')} for CUDA {major}"
                                    for major in majors)
                report.errors.append(
                    f"the NVIDIA driver {report.driver_version} supports CUDA up to {driver_cuda}, but "
                    f"{' and '.join(newer_major)}, which needs a newer driver ({drivers}). Run `uv sync` to "
                    f"install the CUDA 12.9 builds the project uses, or update the NVIDIA driver"
                )
            if newer:
                report.warnings.append(
                    f"the NVIDIA driver {report.driver_version} supports CUDA up to {driver_cuda}, but "
                    f"{' and '.join(newer)}. This usually works (CUDA minor version compatibility), but kernels "
                    f"compiled at runtime from PTX can fail; if you see CUDA errors, update the NVIDIA driver"
                )

    if report.driver_version is not None and not report.gpus:
        report.errors.append("the NVIDIA driver is installed, but it doesn't see any GPU")

    for gpu in report.gpus:
        if gpu.compute_capability < MIN_COMPUTE_CAPABILITY:
            report.errors.append(
                f"GPU {gpu.index} ({gpu.name}) has compute capability "
                f"{'.'.join(map(str, gpu.compute_capability))}, but the PyTorch build that TunaEvolve uses "
                f"needs {'.'.join(map(str, MIN_COMPUTE_CAPABILITY))} or newer (Turing or newer GPUs)"
            )

    if report.gpus and report.cuda_visible_devices is not None:
        if report.cuda_visible_devices.strip() in ("", "-1"):
            report.errors.append(
                f"CUDA_VISIBLE_DEVICES={report.cuda_visible_devices!r} hides every GPU; unset it or list GPU indices"
            )

    if report.foreign_libraries:
        report.warnings.append(
            "LD_LIBRARY_PATH contains CUDA libraries from outside the project's environment "
            f"({', '.join(report.foreign_libraries)}); they can be loaded instead of the ones installed with "
            "PyTorch and vLLM. If you see CUDA errors, remove them from LD_LIBRARY_PATH (e.g. skip `module load cuda`)"
        )


def _parse_version(version: str) -> Tuple[int, int]:
    major, minor, *_ = (version.split("+")[0].split(".") + ["0"])
    return int(major), int(minor)


def _vllm_cuda(version: str) -> Optional[Tuple[int, int]]:
    """The CUDA version a vLLM build is compiled with, from its local version label
    (e.g. 0.32.0+cu129) or, for wheels without one, from VLLM_CUDA_BUILDS."""
    match = re.fullmatch(r"cu(\d+)(\d)", version.partition("+")[2])
    if match:
        return int(match.group(1)), int(match.group(2))
    if "+" in version:
        return None  # a CPU, ROCm, ... build, or a build from source
    return VLLM_CUDA_BUILDS.get(_parse_version(version))


def main() -> None:
    report = diagnose()
    print(report.format())
    sys.exit(1 if report.errors else 0)


if __name__ == "__main__":
    main()
