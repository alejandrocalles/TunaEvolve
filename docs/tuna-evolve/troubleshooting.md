# Troubleshooting

## CUDA and NVIDIA driver issues

### What TunaEvolve needs

`uv sync` installs PyTorch and vLLM with their own copy of the CUDA libraries
(PyTorch 2.9 is built for CUDA 12.8, vLLM 0.13 for CUDA 12.9). You don't need to
install the CUDA Toolkit, and the version of a CUDA Toolkit installed on the
machine (`nvcc --version`, `module load cuda/...`) doesn't matter. What matters
is the **NVIDIA driver**:

| NVIDIA driver | Supports | Works with TunaEvolve? |
|---|---|---|
| 575 or newer | CUDA 12.9+ | Yes (recommended) |
| 525.60.13 to 575 | CUDA 12.0 to 12.8 | Usually, through [CUDA minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). Kernels compiled at runtime from PTX can fail; if you see CUDA errors, update the driver |
| older than 525.60.13 | CUDA 11.x or older | No, update the driver |

You also need a Linux x86_64 machine with an NVIDIA GPU of compute capability
7.0 or newer (Volta or newer, e.g. V100, T4, A100, L4, H100).

### Check your setup

```bash
uv run tuna_doctor
```

It prints the driver version, the CUDA version the driver supports, the CUDA
build of PyTorch, the GPUs, and any problem it finds, with how to fix it. It
exits with code 1 if TunaEvolve can't use the GPUs. Include its output when you
report a problem.

`uv run main.py` runs the same checks at startup and stops if one of them
fails. If you are sure the check is wrong, you can skip it with
`TUNA_SKIP_CUDA_CHECK=1 uv run main.py`.

You can also look at `nvidia-smi`: the "CUDA Version" in its header is the
newest CUDA version the **driver** supports, not an installed toolkit.

### Common errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `The NVIDIA driver on your system is too old`, `CUDA driver version is insufficient for CUDA runtime version` | The driver doesn't support CUDA 12 | Update the NVIDIA driver (see the table above) |
| `PTX was compiled with an unsupported toolchain`, `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` | The driver supports an older CUDA 12 than PyTorch/vLLM were built for, and a kernel is compiled at runtime | Update the NVIDIA driver to 575 or newer |
| `no kernel image is available for execution on the device` | The GPU is too old (compute capability below 7.0) | Use a newer GPU |
| `Failed to initialize NVML: Driver/library version mismatch` | The driver was updated, but the old one is still loaded | Reboot the machine |
| `torch.cuda.is_available()` is `False`, or a component test says `a GPU was found, but it can't be used` | Any of the above, or `CUDA_VISIBLE_DEVICES` hides the GPUs | Run `uv run tuna_doctor` |
| `vLLM server exited with code ... before it was ready` / `failed to start in ...s` | Many possible causes; the message says when the logs show a CUDA error | Read `vllm_logs/vllm.err` in the run's output directory, then run `uv run tuna_doctor` |
| Errors mentioning `libcudart.so`, `libcublas.so`, `libnccl.so` or undefined symbols | CUDA libraries from `LD_LIBRARY_PATH` (e.g. from `module load cuda`) are loaded instead of the ones installed by `uv sync` | Don't load a CUDA module, or remove CUDA directories from `LD_LIBRARY_PATH`, before `uv run` |

### Updating the driver

How to update the driver depends on the machine:

- **Your own machine**: install a newer driver from your Linux distribution's
  packages or from [NVIDIA](https://www.nvidia.com/en-us/drivers/), then reboot.
- **A cluster or shared server**: you usually can't change the driver; ask the
  administrators. Some clusters have nodes with different drivers; run
  `uv run tuna_doctor` on a compute node, not on the login node.
- **Data center GPUs (e.g. A100, H100) with an old driver**: NVIDIA's
  [forward compatibility package](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)
  (`cuda-compat`) lets newer CUDA versions run on an older driver without
  updating it. It doesn't work on consumer GPUs.

### Why there's a single build

TunaEvolve doesn't offer a separate installation for each CUDA version:

- **There is no older build to offer.** vLLM 0.13, the oldest version TunaEvolve
  supports, is only published for
  [CUDA 12.9 and 13.0](https://wheels.vllm.ai/0.13.0/). Supporting an older
  CUDA build would mean using an older vLLM, along with versions of PyTorch, TRL
  and Transformers that work with it.
- **Most machines shouldn't need one.** NVIDIA's minor version compatibility
  covers drivers from 525.60.13 onwards, including those made for CUDA 12.4. The
  exception is kernels compiled at runtime from PTX, which need a newer driver.

If your driver supports CUDA 12 but you still get CUDA errors, update the driver
as described above, and please report the problem with the output of
`uv run tuna_doctor`.
