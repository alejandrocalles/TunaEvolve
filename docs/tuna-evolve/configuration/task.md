# Task settings

A task file in `configs/task/` says how programs are evaluated, what the model
is told about the problem, and, optionally, what to check or record around
the run. Most of its keys belong to no class: they name Python functions that
`main.py` and the evaluation jobs call. The rest are values it sets in
`evo_config` and `job_config`.

| | |
|---|---|
| Set in | `configs/task/<name>.yaml`, selected with `task@_global_: <name>` |
| Read by | `shinka/eval_hydra.py` (`evaluate_function`), `shinka/core/task_hooks.py` (the hooks), `main.py` |
| Origin | ShinkaEvolve (`evaluate_function`, `distributed_job_config`); TunaEvolve (the hooks, `run_fingerprint`) |

How to write a task step by step is in [new-task.md](../new-task.md). This
page is the reference for its keys.

```yaml
# a minimal task file
evaluate_function:
  _target_: examples.my_task.evaluate.main
  program_path: ???
  results_dir: ???

distributed_job_config:
  _target_: shinka.launch.SlurmCondaJobConfig
  eval_program_path: "shinka/eval_hydra.py"
  time: "00:10:00"

job_config:
  time: ${distributed_job_config.time}

evo_config:
  task_sys_msg: |
    You are an expert in ...
  language: "python"
  init_program_path: "examples/my_task/initial.py"
  run_fingerprint:
    task: "my_task"
    objective: "maximize ..."

exp_name: "tuna_my_task"
```

## Evaluation

### `evaluate_function`

| Type | Default | In `configs/` |
|---|---|---|
| mapping with `_target_` | none (required with `shinka/eval_hydra.py`) | e.g. `examples.linear_codes.evaluate.main` |

The function that evaluates one program. `_target_` is its import path from
the repository root. `program_path` and `results_dir` must be `???`: they
are filled in for each evaluation. Every other key is passed to the function
as a keyword argument:

```yaml
evaluate_function:
  _target_: examples.linear_codes_tk.evaluate.main
  program_path: ???
  results_dir: ???
  length: 50
  budget_seconds: 60
  threads: ${distributed_job_config.cpus}
```

**How it is called.** The runner doesn't call this function itself. Each
evaluation is a job (see [jobs/job-config.md](./jobs/job-config.md)) that runs:

```bash
python shinka/eval_hydra.py --program_path <program> --results_dir <folder>
```

`eval_hydra.py` looks for the configuration of the run in
`<folder>/.hydra/config.yaml`, then in the parent folders, up to two levels
up. The results folder of a program is
`<output_dir>/gen_<g>_branch_<b>/results`, so it finds `<output_dir>/.hydra/`.
It fills in `program_path` and `results_dir` with absolute paths, moves to
the folder of the function's module (e.g. `examples/linear_codes_tk/`), and
calls the function through `hydra.utils.instantiate`. Because of this:

- data files next to `evaluate.py` can be opened with relative paths;
- the configuration is read again, unresolved, in each job, so
  interpolations such as `${distributed_job_config.cpus}` resolve the same
  way as in the run;
- the job's Python environment must be able to import the module. Local jobs
  use the `python` on the `PATH`, the project's environment under `uv run`.

This only happens if the job runs `shinka/eval_hydra.py`, which is what
`eval_program_path` of the job configuration names in every task of
`configs/`. If `eval_program_path` names the task's `evaluate.py` instead,
the script is run directly with `--program_path` and `--results_dir`, and
`evaluate_function` isn't used.

The function must write `correct.json` and `metrics.json` in `results_dir`
(`run_shinka_eval` does it); see [new-task.md](../new-task.md#step-3-write-evaluatepy).

### `distributed_job_config`

| Type | Default | In `configs/` |
|---|---|---|
| mapping with `_target_` | none | a `SlurmCondaJobConfig` in each task |

The job configuration of the task when it runs on a Slurm cluster: partition,
time limit, CPUs, GPUs and memory. It is a
[`SlurmCondaJobConfig`](./jobs/slurm-conda-job-config.md) in every task of
`configs/`. Which job configuration is used depends on the cluster group:

- `cluster@_global_: local` (the TunaEvolve default) sets `job_config` to a
  `LocalJobConfig` and takes only `eval_program_path` from
  `distributed_job_config`. Tasks also copy its `time` into
  `job_config.time`, so the time limit is the same locally.
- `cluster@_global_: remote` and `gcp` set `job_config: ${distributed_job_config}`,
  and `gcp` also sets the partition.

A task's other keys can refer to it, e.g.
`threads: ${distributed_job_config.cpus}`, so the evaluator uses as many
threads as a Slurm job would get.

### `job_config.time` (in the task)

Tasks set `job_config.time: ${distributed_job_config.time}`. With the local
cluster this is the time limit of each evaluation (see
[local-job-config.md](./jobs/local-job-config.md#time)). The tasks'
`run_fingerprint` and `launch_validation_hook` read it back with
`${oc.select:job_config.time,null}`, which gives `null` when no limit is set.

## What the model is told

These keys are fields of [`EvolutionConfig`](./evolution/evolution-config.md)
that belong with the task, so task files set them. The most important ones:

| Key | What it is |
|---|---|
| [`evo_config.task_sys_msg`](./evolution/evolution-config.md#task_sys_msg) | the description of the problem, first in the system message of every prompt |
| [`evo_config.language`](./evolution/evolution-config.md#language) | the language of the programs |
| [`evo_config.init_program_path`](./evolution/evolution-config.md#init_program_path) | the initial program, evaluated as generation 0 |
| [`evo_config.use_text_feedback`](./evolution/evolution-config.md#use_text_feedback) | whether the evaluator's text feedback is shown to the model |
| [`evo_config.run_fingerprint`](./evolution/evolution-config.md#run_fingerprint) | what defines the scores, checked when a run is resumed |
| [`evo_config.job_type`](./evolution/evolution-config.md#job_type) | set to `slurm_conda` by tasks and overridden by the cluster group |

`task_sys_msg` can use interpolations: the linear codes task writes
`${evaluate_function.run_timeout_seconds}` in its message, so the stated
time limit follows the configuration.

## Hooks

Three optional hooks, each a Python function named by `_target_`, like
`evaluate_function`. Their other keys are passed as keyword arguments.
`main.py` and `shinka_launch` both call them. See
[`configs/task/linear_codes_tk.yaml`](../../../configs/task/linear_codes_tk.yaml),
which uses all three.

### `launch_validation_hook`

| Type | Default | In `configs/` |
|---|---|---|
| mapping with `_target_`, optional | none | `examples.linear_codes_tk.task.validate_launch` |

Called once at launch, before anything else (before the CUDA check and the
first evaluation). It refuses the launch by raising an exception; its return
value is ignored. Use it for checks that depend on several settings at once.
`linear_codes_tk`, for example, checks that the budget of an evaluation
(`budget_seconds × eval_seeds`) fits within the job's time limit:

```yaml
launch_validation_hook:
  _target_: examples.linear_codes_tk.task.validate_launch
  budget_seconds: ${evaluate_function.budget_seconds}
  eval_seeds: ${evaluate_function.eval_seeds}
  job_time: ${oc.select:job_config.time,null}
```

### `task_msg_builder`

| Type | Default | In `configs/` |
|---|---|---|
| mapping with `_target_`, optional | none | `examples.linear_codes_tk.task.build_task_msg` |

Called once at launch, after the validation hook. It returns the system
message of the task, which replaces `evo_config.task_sys_msg`. Use it when the
message depends on the task's constants in ways that interpolation can't
express, such as tables or computed bounds.

- `evo_config.task_sys_msg` must be `null`: a task that sets both is refused.
- It must return a non-empty string.
- The message is set after the configuration is resolved, so a `${...}` in it
  is kept as text. The message is printed at start-up.

### `post_evaluation_hook`

| Type | Default | In `configs/` |
|---|---|---|
| mapping with `_target_`, optional | none | `examples.linear_codes.records.save_record` |

Called after each evaluated program is added to the database, generation 0
included, with two more keyword arguments: `program` (a copy of the stored
`Program`) and `results_dir` (a `pathlib.Path` to the folder of its evaluation
results). It only observes the run. Changes it makes to `program` aren't
stored, and an exception it raises is logged with a warning and otherwise
ignored. It runs in the runner's process and blocks it, so keep it quick.
The linear codes tasks use it to save every code that reaches the best known
distance:

```yaml
post_evaluation_hook:
  _target_: examples.linear_codes.records.save_record
  records_dir: ${output_dir}/records
  best_known_distance: 18
```

## Naming

### `exp_name`

The name of the experiment, used in the output folder. Every task must set
it. See [run.md](./run.md#exp_name).

## See also

- [new-task.md](../new-task.md): writing a task, step by step.
- [evolution/evolution-config.md](./evolution/evolution-config.md): the
  `evo_config` keys a task sets.
- [jobs/job-config.md](./jobs/job-config.md): how evaluation jobs are run.
