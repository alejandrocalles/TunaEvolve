# `LocalJobConfig`

Evaluations run as subprocesses on the machine that runs `main.py`. This is
TunaEvolve's default.

| | |
|---|---|
| Class | `shinka.launch.LocalJobConfig` ([`shinka/launch/scheduler.py`](../../../../shinka/launch/scheduler.py)), a [`JobConfig`](./job-config.md) |
| YAML key | `job_config`, with `evo_config.job_type: local` |
| Set in | `configs/cluster/local.yaml`; `time` by the task file |
| Read by | `JobScheduler`, `shinka/launch/local.py` |
| Origin | ShinkaEvolve |

```yaml
# configs/cluster/local.yaml, with the time limit the task adds
job_config:
  _target_: shinka.launch.LocalJobConfig
  eval_program_path: ${distributed_job_config.eval_program_path}   # shinka/eval_hydra.py
  time: ${distributed_job_config.time}                             # from the task, e.g. "00:10:00"

evo_config:
  job_type: "local"
```

Each job is started with `subprocess.Popen` from the folder `main.py` was
launched from. Its output is written to `job_log.out` and `job_log.err` in the
program's `results/` folder. The runner checks the jobs every 2 seconds.

The command starts with `python`, the first one on the `PATH`, not
necessarily the interpreter of `main.py`. Under `uv run`, that is the
project's environment.

**How many run at once** depends on `evo_config.max_parallel_jobs` and on how
patches come in (see
[evolution-config.md](../evolution/evolution-config.md#max_parallel_jobs)).
The evaluations share the machine with the vLLM server (during evolution
periods), so keep their CPU and memory needs in mind. To run evaluations on
GPUs without competing with vLLM, use `CUDA_VISIBLE_DEVICES` in the
evaluator, or a Slurm job configuration.

Fields of every job configuration: [`eval_program_path`](./job-config.md#eval_program_path),
[`extra_cmd_args`](./job-config.md#extra_cmd_args).

## Parameters

### `time`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | `${distributed_job_config.time}`, set by each task (e.g. `00:10:00`) |

The time limit of each evaluation, as `hh:mm:ss`. Other formats, such as
Slurm's `1-00:00:00` or `10:00`, are refused when the limit is first
checked. A job still running past it is killed, and the program is recorded
as timed out (status `timeout` in `metadata["evaluation"]`). Only the job's
own process is killed (`python`, or `conda run` with `conda_env`), not the
processes it started. An evaluator that starts worker processes should stop
them itself, e.g. with `run_timeout_seconds` of `run_shinka_eval`.

- **Generation 0 isn't limited.** The initial program is evaluated
  synchronously, without the time-out check, so it always runs to the end.
  If it runs past the limit without writing results, it is only *suspected*
  of timing out. Time the initial program before a run (see
  [configure.md](../../configure.md#step-2-the-task)).
- **`null` means no limit.** An evolved program that loops forever then
  holds its job until the run is stopped. Set a limit, or make the
  evaluator stop slow programs itself (`run_timeout_seconds` of
  `run_shinka_eval`).
- The task's `run_fingerprint` records it (`evaluation_time_limit`), so
  changing it refuses to resume a run. A program stopped sooner scores
  differently.

Give it a margin over the evaluation's own time limits: loading Python and
the evaluator's imports takes time too.

### `conda_env`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | not set |

A conda environment to evaluate in: the command becomes
`conda run -n <conda_env> python <eval_program_path> ...`. Use it when the
evaluator needs packages that conflict with TunaEvolve's environment. The
environment must have the evaluator's dependencies, and, with
`shinka/eval_hydra.py`, `hydra-core` and the `shinka` package.

With `null`, the job uses the `python` of the current environment.

## See also

- [job-config.md](./job-config.md): the common fields and how the job type is
  chosen.
- [task.md](../task.md#job_configtime-in-the-task): how tasks set the time
  limit.
