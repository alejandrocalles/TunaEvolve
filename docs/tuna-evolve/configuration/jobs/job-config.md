# `JobConfig`

The base class of the job configurations: how each program is evaluated, as a
separate process on this machine or as a Slurm job. This page covers the
fields every job configuration has, and how the right class is chosen. The
fields of each kind of job are on its own page.

| | |
|---|---|
| Class | `shinka.launch.JobConfig` ([`shinka/launch/scheduler.py`](../../../../shinka/launch/scheduler.py)) |
| Subclasses | [`LocalJobConfig`](./local-job-config.md), [`SlurmCondaJobConfig`](./slurm-conda-job-config.md), [`SlurmDockerJobConfig`](./slurm-docker-job-config.md) |
| YAML keys | `job_config` (used by the run), `distributed_job_config` (the task's Slurm settings) |
| Set in | `configs/cluster/*.yaml` and the task file |
| Read by | `JobScheduler` |
| Origin | ShinkaEvolve |

## Choosing the kind of job

Two settings must agree: the class of `job_config`, and
`evo_config.job_type`, which tells the scheduler how to submit and monitor
the jobs.

| `evo_config.job_type` | `job_config` class | Where the evaluation runs |
|---|---|---|
| `local` | `LocalJobConfig` | a subprocess on this machine |
| `slurm_conda` | `SlurmCondaJobConfig` | a Slurm job, in a conda environment |
| `slurm_docker` | `SlurmDockerJobConfig` | a Slurm job, in a Docker container |

The cluster group sets both:

| Group | `job_config` | `evo_config.job_type` |
|---|---|---|
| `cluster@_global_: local` (TunaEvolve's default) | a `LocalJobConfig`, with `eval_program_path` from `distributed_job_config` | `local` |
| `cluster@_global_: remote` | `${distributed_job_config}`, the task's `SlurmCondaJobConfig` | `slurm_conda` (set by the task) |
| `cluster@_global_: gcp` | as `remote`, with `partition: "a3,aisci"` | `slurm_conda` |

With TunaEvolve, keep evaluations local (the default) unless the evaluations
need a cluster. The launcher, the vLLM server and the training already run
on the machine that runs `main.py`.

## How a job runs

For each program, the scheduler runs:

```bash
python <eval_program_path> --program_path <program> --results_dir <folder> [extra_cmd_args...]
```

In the `local` and `slurm_conda` jobs, this runs from the folder `main.py`
was launched from. For Docker, the paths are under `/workspace/` (see
[slurm-docker-job-config.md](./slurm-docker-job-config.md)). The program is
`<results_dir>/gen_<g>_branch_<b>/main.<ext>`, and its results folder the
`results/` next to it. The job must write `correct.json` and `metrics.json`
there. The runner reads them once the job ends, along with the job's output
and any time-out.

## Fields of every job configuration

### `eval_program_path`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `"evaluate.py"` | `shinka/eval_hydra.py` in every task |

The script that each job runs, relative to the folder `main.py` is launched
from.

- `shinka/eval_hydra.py` (recommended): a generic entry point that reads the
  run's configuration and calls the task's `evaluate_function` with its
  arguments (see [task.md](../task.md#evaluate_function)). The evaluator's
  parameters then live in the task file, and can be interpolated.
- A task's `evaluate.py`: the script is run directly, with `--program_path`
  and `--results_dir` as its only arguments (plus `extra_cmd_args`), and
  `evaluate_function` is ignored.

The class default, `evaluate.py`, is a file in the working directory, which
is rarely what is wanted with `main.py`.

### `extra_cmd_args`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | not set |

More arguments for the evaluation script, as `--<key> <value>`. A `true`
value passes the flag alone (`--<key>`), a `false` one leaves it out, and
other values are converted with `str`. The keys are used as they are, with
no conversion of `_` to `-`.

```yaml
job_config:
  extra_cmd_args:
    num_experiments: 5     # --num_experiments 5
    fast: true             # --fast
```

With `shinka/eval_hydra.py`, prefer arguments of `evaluate_function`:
`eval_hydra.py` accepts only `--program_path` and `--results_dir`, and fails
on any other argument.

## Checked at start-up

- `JobScheduler` refuses a `job_type` other than `local`, `slurm_docker` and
  `slurm_conda`.
- The class of `job_config` isn't checked against `job_type` at start-up. A
  mismatch fails at the first evaluation, on an assertion of the scheduler.

## See also

- [local-job-config.md](./local-job-config.md), [slurm-conda-job-config.md](./slurm-conda-job-config.md),
  [slurm-docker-job-config.md](./slurm-docker-job-config.md): the fields of
  each kind of job.
- [task.md](../task.md#distributed_job_config): `distributed_job_config`, and
  how tasks share its time limit with local jobs.
