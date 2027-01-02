# `SlurmCondaJobConfig`

Evaluations run as Slurm jobs, in a conda environment on the compute nodes.
Every task in `configs/` describes its Slurm jobs with this class, in
`distributed_job_config`.

| | |
|---|---|
| Class | `shinka.launch.SlurmCondaJobConfig` ([`shinka/launch/scheduler.py`](../../../../shinka/launch/scheduler.py)), a [`JobConfig`](./job-config.md) |
| YAML keys | `distributed_job_config` (every task); `job_config` with `cluster@_global_: remote` or `gcp`, and `evo_config.job_type: slurm_conda` |
| Set in | the task file; `configs/cluster/gcp.yaml` (`partition`) |
| Read by | `JobScheduler`, `shinka/launch/slurm.py` |
| Origin | ShinkaEvolve |

```yaml
# configs/task/linear_codes.yaml
distributed_job_config:
  _target_: shinka.launch.SlurmCondaJobConfig
  modules:
  - "cuda/12.4"
  - "cudnn/8.9.7"
  - "hpcx/2.20"
  eval_program_path: "shinka/eval_hydra.py"
  conda_env: "shinka"
  time: "00:10:00"
  cpus: 1
  gpus: 0
  mem: "8G"
```

Each evaluation writes an `sbatch` script to a temporary file and submits it
with `sbatch`. The script, in short (see `SBATCH_CONDA_TEMPLATE` in
`shinka/launch/slurm.py`):

```bash
#SBATCH --time=<time> --partition=<partition> --nodes=1 --ntasks=1
#SBATCH --cpus-per-task=<cpus> --gres=gpu:<gpus> --mem=<mem>
module --quiet purge
module load <each entry of modules>
source $(conda info --base)/etc/profile.d/conda.sh
conda activate <conda_env>
python <eval_program_path> --program_path <program> --results_dir <folder>
```

The job's output goes to `job_log.out` and `job_log.err` in the program's
`results/` folder. The runner polls `squeue` until the job leaves the queue.
When the job wrote no results, it asks `sacct` whether the job timed out or
was cancelled.

With TunaEvolve, `main.py` must run where `sbatch` works (a login node, or
inside an allocation), and the results folder must be on a filesystem that
the compute nodes share. The training and the vLLM server still run where
`main.py` runs.

Fields of every job configuration: [`eval_program_path`](./job-config.md#eval_program_path),
[`extra_cmd_args`](./job-config.md#extra_cmd_args).

## Parameters

### `conda_env`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `""` | `shinka` |

The conda environment activated in the job. It needs the evaluator's
dependencies, and, with `shinka/eval_hydra.py`, `hydra-core` and the `shinka`
package. An empty string skips the activation, and the job uses whatever
`python` the node's default environment provides. `conda` must be on the
`PATH` of the job after the modules are loaded.

### `modules`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str] \| None` | `None` (no module) | `cuda/12.4`, `cudnn/8.9.7`, `hpcx/2.20` |

Environment modules loaded in the job (`module load <name>`), after
`module --quiet purge`. The purge unloads every module the job inherited
first. The names depend on the cluster. The values in `configs/` come from
one cluster, so replace them with your cluster's modules. Use `[]` on a
cluster without environment modules: the `module purge` line then fails,
and the script goes on.

### `partition`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"gpu"` | not set in the tasks (so `gpu`); `a3,aisci` (`cluster/gcp.yaml`) |

The Slurm partition (`--partition`). Several partitions can be given,
separated by commas, and the job runs on the first that can take it.

### `time`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"01:00:00"` | `00:10:00` in every task |

The job's time limit (`--time`), as `hh:mm:ss`. TunaEvolve also reads it to
classify jobs that wrote no results. It parses only `hh:mm:ss`, so don't use
Slurm's other formats (`1-00:00:00`, `30`): they fail when the first result
is classified. The tasks copy it into `job_config.time`, so local runs use
the same limit, and the task's `run_fingerprint` records it.

Include the job's start-up in the budget: queueing doesn't count, but loading
the modules and the environment does.

### `cpus`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | `1`; `8` in `linear_codes_tk` |

CPUs per job (`--cpus-per-task`). `linear_codes_tk` passes it to its
evaluator as the number of threads (`threads: ${distributed_job_config.cpus}`),
so it affects local runs too.

### `gpus`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | `0` in every task |

GPUs per job (`--gres=gpu:<gpus>`). Keep `0` for CPU-only evaluations: a GPU
per evaluation is expensive, and jobs wait longer for one.

### `mem`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `"8G"` | `8G` |

Memory per job (`--mem`), in Slurm's format (`8G`, `16000M`). `null` leaves
it to the partition's default.

## See also

- [job-config.md](./job-config.md): the common fields and how the job type is
  chosen.
- [slurm-docker-job-config.md](./slurm-docker-job-config.md): Slurm jobs in a
  container instead.
- [task.md](../task.md#distributed_job_config): how the task's Slurm settings
  are shared with local runs.
