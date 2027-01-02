# Run settings

The top-level keys that name a run, place its outputs, and set how much it
logs. They belong to no class: `main.py` and Hydra read them directly.

| | |
|---|---|
| Set in | [`configs/tuna_config.yaml`](../../../configs/tuna_config.yaml); `exp_name` in the task file, `variant_suffix` in the variant file |
| Read by | `main.py`, Hydra (`hydra.run.dir`), and the other settings through interpolation (`${output_dir}`) |
| Origin | ShinkaEvolve (`configs/config.yaml`), reused by TunaEvolve |

```yaml
# configs/tuna_config.yaml
verbose: true
results_dir: results
run_name: ${now:%Y.%m.%d}${now:%H%M%S}

output_dir: ${results_dir}/${exp_name}/${run_name}${variant_suffix}

hydra:
  run:
    dir: ${output_dir}
```

With the default files, a run writes its outputs to a folder like
`results/shinka_linear_codes/2027.01.02153045_example/`.

## The output folder

### `output_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str` (interpolation) | none | `${results_dir}/${exp_name}/${run_name}${variant_suffix}` |

This is the folder of the run. Everything the run writes lives under it,
because the other settings point at it:

| Setting | Value in `configs/` | What goes there |
|---|---|---|
| `hydra.run.dir` | `${output_dir}` | `.hydra/` (the merged configuration) |
| `evo_config.results_dir` | `${output_dir}` | the database, a folder per program (`gen_<g>_branch_<b>/`), `best/`, `evolution_run.log`, `experiment_config.yaml`, `meta_memory.json`, stop records, the launch records (`run_launches.jsonl`, `launches/`) |
| `db_config.snapshot_dir` | `null`: `<results_dir>/snapshots` | the database snapshots, if `db_config.snapshot_interval_minutes` is set |
| `training_config.base_output_dir` | `${output_dir}/dpo_checkpoints` | the model of each period |
| `training_config.log_dir` | `${output_dir}/training_logs` | the records of each training period |
| `vllm_config.log_dir` | `${output_dir}/vllm_logs` | the output of the vLLM server |
| `post_evaluation_hook.records_dir` (linear codes tasks) | `${output_dir}/records` | the task's own records |

The [output folder](../overview.md#the-output-folder) section of the
overview shows what each file holds.

Keep `hydra.run.dir` and `evo_config.results_dir` equal to `output_dir`. An
evaluation job finds the configuration of its run by looking for `.hydra/` in
its results folder, then in its parents, up to two levels up (see
[task.md](./task.md#evaluate_function)).

Changing the formula itself is rarely useful: change its parts instead.

### `results_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | none | `results` |

The root folder of all runs, relative to the folder `main.py` is launched
from (Hydra doesn't change the working directory). Set it to an absolute
path to keep the results on another disk, e.g.
`results_dir=/scratch/$USER/tuna`.

Not to be confused with `evo_config.results_dir`, which is the folder of one
run (`${output_dir}`).

### `exp_name`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | none | set by each task, e.g. `shinka_linear_codes` |

The name of the experiment, the second level of `output_dir`. It groups the
runs of a task. A task file must set it, or `output_dir` can't be resolved.

### `run_name`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | none | `${now:%Y.%m.%d}${now:%H%M%S}`, e.g. `2027.01.02153045` |

The name of the run, the launch time by default. Setting it to the name of an
existing run resumes that run, because its `output_dir`, and so its database,
is the same:

```bash
uv run main.py variant@_global_=my_variant run_name=2027.01.02153045
```

Only runs without training can be resumed. With training, `main.py` refuses
to start when the checkpoints folder already holds checkpoints, because it
would overwrite them (see
[dpo-training-config.md](./training/dpo-training-config.md#base_output_dir)).
On resuming, see also the run fingerprint in
[evolution-config.md](./evolution/evolution-config.md#run_fingerprint).

### `variant_suffix`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | none | set by each variant, e.g. `_example`, `_default` |

This is appended to `run_name`, so the folder says which variant produced it.
Each variant file must set it, or `output_dir` can't be resolved. Start it
with `_` to keep the folder name readable.

## Logging

### `verbose`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | none | `true` (`tuna_config.yaml`); `false` in ShinkaEvolve's `config.yaml` |

This is passed to the evolution runner, the LLM clients and the launcher. With
`true`:

- the runner writes its log to `<output_dir>/evolution_run.log` as well as to
  the console;
- each applied patch is shown as a table (model, patch type, costs, errors);
- the LLM clients log each query, its model and its cost, and the
  model-selection strategy prints its state after each update.

With `false`, most of the runner's messages are dropped and no log file is
written. Keep `true` for real runs: the log file is often the only record of
why a patch or an evaluation failed.

## Other top-level keys

A task may add top-level keys of its own, to reuse a value in several places
through interpolation. `configs/task/novelty_generator.yaml`, for example,
sets `novelty_generator_number_of_samples` and refers to it twice. TunaEvolve
ignores such keys.

## See also

- [README.md](./README.md): how Hydra merges the files.
- [task.md](./task.md): the task keys, including `exp_name`.
