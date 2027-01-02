# Troubleshooting

## CUDA and NVIDIA driver issues

### What TunaEvolve needs

`uv sync` installs PyTorch and vLLM with their own copy of the CUDA libraries
(PyTorch 2.13 and vLLM 0.32, both built for CUDA 12.9, from the CUDA 12.9
package indexes set in `pyproject.toml`). You don't need to install the CUDA Toolkit,
and the version of a CUDA Toolkit installed on the
machine (`nvcc --version`, `module load cuda/...`) doesn't matter. What matters
is the **NVIDIA driver**:

| NVIDIA driver | Supports | Works with TunaEvolve? |
|---|---|---|
| 575 or newer | CUDA 12.9+ | Yes (recommended) |
| 525.60.13 to 575 | CUDA 12.0 to 12.8 | Usually, through [CUDA minor version compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/minor-version-compatibility.html). Kernels compiled at runtime from PTX can fail; if you see CUDA errors, update the driver |
| older than 525.60.13 | CUDA 11.x or older | No, update the driver |

You also need a Linux x86_64 machine with an NVIDIA GPU of compute capability
7.5 or newer (Turing or newer, e.g. T4, RTX 2080, A100, L4, H100).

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
| `no kernel image is available for execution on the device` | The GPU is too old (compute capability below 7.5) | Use a newer GPU |
| `uv run tuna_doctor` says that PyTorch or vLLM `was built for CUDA 13.0` | They were installed from PyPI (e.g. with `pip install`), whose builds are for CUDA 13.0, instead of the CUDA 12.9 builds the project uses | Run `uv sync`, which reinstalls the versions in `uv.lock` |
| `Failed to initialize NVML: Driver/library version mismatch` | The driver was updated, but the old one is still loaded | Reboot the machine |
| `torch.cuda.is_available()` is `False`, or a component test says `a GPU was found, but it can't be used` | Any of the above, or `CUDA_VISIBLE_DEVICES` hides the GPUs | Run `uv run tuna_doctor` |
| `vLLM server exited with code ... before it was ready` / `failed to start in ...s` | Many possible causes; the message says when the logs show a CUDA error | Read `vllm.err` in the folder the message names (under `vllm_logs/` in the run's output directory), then run `uv run tuna_doctor` |
| Errors mentioning `libcudart.so`, `libcublas.so`, `libnccl.so` or undefined symbols | CUDA libraries from `LD_LIBRARY_PATH` (e.g. from `module load cuda`) are loaded instead of the ones installed by `uv sync` | Don't load a CUDA module, or remove CUDA directories from `LD_LIBRARY_PATH`, before `uv run` |
| `Could not find nvcc and default cuda_home='/usr/local/cuda' doesn't exist` in `vllm.err` | vLLM tried to compile a FlashInfer kernel at startup, which needs the CUDA compiler (`nvcc`); `uv sync` installs the CUDA libraries but not the compiler. TunaEvolve turns off FlashInfer sampling (`VLLM_USE_FLASHINFER_SAMPLER=0`), which vLLM 0.32 otherwise compiles without checking for `nvcc`, so another feature needs it | The traceback names the feature: turn it off with its `VLLM_*` setting, or install the CUDA 12.9 toolkit and `ninja` and set `CUDA_HOME`. With a toolkit, you can turn FlashInfer sampling back on by adding `VLLM_USE_FLASHINFER_SAMPLER=1` to `.env` |

Without a CUDA toolkit, `vllm.err` starts with the warning `FlashInfer kernels are
disabled: flashinfer-cubin is not installed and nvcc ... is missing`. That's
expected: vLLM uses its other kernels instead. `vllm download-kernels`, which
the warning suggests, installs packages that the next `uv sync` removes.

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

- **There is no older build to offer.** vLLM 0.32, the version TunaEvolve
  uses, is only published for
  [CUDA 12.9 and 13.0](https://wheels.vllm.ai/0.32.0/). TunaEvolve uses the CUDA
  12.9 build, which works with more drivers. Supporting an older CUDA build
  would mean using an older vLLM, along with versions of PyTorch, TRL and
  Transformers that work with it.
- **vLLM 0.32 is the last version built for CUDA 12.9.** Newer versions, and the
  builds of PyTorch and vLLM on PyPI, are for CUDA 13, which needs a driver 580
  or newer.
- **Most machines shouldn't need one.** NVIDIA's minor version compatibility
  covers drivers from 525.60.13 onwards, including those made for CUDA 12.4. The
  exception is kernels compiled at runtime from PTX, which need a newer driver.

If your driver supports CUDA 12 but you still get CUDA errors, update the driver
as described above, and please report the problem with the output of
`uv run tuna_doctor`.

## A damaged database

If a run's database (`evolution_db.sqlite` in its output folder) is damaged,
e.g. `database disk image is malformed`, or was opened from another machine
while the run wrote it, restore it from its newest snapshot, if the run takes
them (`db_config.snapshot_interval_minutes`, see
[configure.md](./configure.md)):

1. Stop the run, and make sure no process uses the database.
2. Keep the damaged files aside: rename `evolution_db.sqlite`,
   `evolution_db.sqlite-wal` and `evolution_db.sqlite-shm`.
3. Copy the newest snapshot, `snapshots/evolution_db.<time>.sqlite`, to
   `evolution_db.sqlite`. Don't move it: the snapshots must stay as they are.
4. Resume the run by launching it again with the same `run_name` (a run with
   training can't be resumed: see [configure.md](./configure.md)).

The programs evaluated after the snapshot was taken (its time is in its name,
in UTC) are lost from the database. The resumed run starts again from the
generation after the newest one in the snapshot, and writes over the folders
of the lost programs (`gen_<g>_branch_<b>/`): copy them aside first if you
need them.
