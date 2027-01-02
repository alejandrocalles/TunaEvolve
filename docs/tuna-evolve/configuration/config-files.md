# The files in `configs/`

A catalog of the configuration files that ship with the repository: what each
one sets, and which launcher it works with. It ends with how to make a
configuration of your own. How Hydra merges the files is explained in
[README.md](./README.md#how-a-configuration-is-put-together).

```
configs/
├── tuna_config.yaml        # entry point of main.py (TunaEvolve)
├── config.yaml             # entry point of shinka_launch (ShinkaEvolve, no training)
├── cluster/                # where evaluations run: job_config, evo_config.job_type
├── database/               # db_config
├── evolution/              # evo_config
├── inference/              # vllm_config (main.py only)
├── task/                   # the problem: evaluate_function, evo_config.task_sys_msg, ...
├── training/               # training_config (main.py only)
└── variant/                # combinations of the above, plus the settings of one run
```

## Entry points

| File | Launcher | Default files |
|---|---|---|
| `tuna_config.yaml` | `uv run main.py` | `island_small`, `small_budget`, `linear_codes`, `local`, `dpo`, `single_gpu`, and the variant `tuna_linear_codes_example` (which switches to `tuna_small_budget`) |
| `config.yaml` | `uv run shinka_launch` | `island_small`, `small_budget`, `linear_codes`, `local`, and the variant `linear_codes_example`. No training or inference group. `verbose: false` |

Both set `results_dir`, `run_name`, `output_dir` and `hydra.run.dir` (see
[run.md](./run.md)). `tuna_config.yaml` also declares the run-safety settings
of `evo_config`, so that they can be set from the command line.

## `evolution/`: `evo_config`

| File | For | Generations | Branches | Parallel jobs | Models | Other settings |
|---|---|---|---|---|---|---|
| `tuna_small_budget.yaml` | `main.py` | 20 | 8 | 4 | `gemini-3-flash-preview`, `local-google/gemma-3-12b-it` | `full`/`diff` at 0.5 each; 10 patch attempts; `gemini-embedding-001`; `async_llm_client_config` |
| `small_budget.yaml` | `shinka_launch` | 20 | 3 | 1 | `gpt-6.2-sol` | `diff`/`full` at 0.5 each; 10 patch attempts; `text-embedding-3-small` |
| `medium_budget.yaml` | `shinka_launch` | 100 | 6 (default) | 10 | six API models, UCB selection | `diff`/`full`/`cross` at 0.6/0.3/0.1; 3 attempts; meta-recommendations every 10 programs (`gpt-6.2-sol`) |
| `large_budget.yaml` | `shinka_launch` | 300 | 6 (default) | 6 | five API models, UCB selection | `diff`/`full`/`cross` at 0.4/0.4/0.2; 3 attempts; meta-recommendations every 10 programs (`gpt-6.2-sol`) |

**Only `tuna_small_budget.yaml` works with `main.py`.** The others lack
`async_llm_client_config`, which `TunaEvolutionRunner` requires. To use their
settings with `main.py`, copy one and add an `async_llm_client_config` with
one entry per model. All of them set `results_dir: ${output_dir}`. See
[evolution/evolution-config.md](./evolution/evolution-config.md).

## `database/`: `db_config`

| File | Islands | Archive | Parent selection | Migration |
|---|---|---|---|---|
| `island_small.yaml` | 2 | 20 | `power_law` (the class default), `exploitation_ratio: 0.2` | every 10 generations, 10% |
| `island_medium.yaml` | 2 | 40 | `weighted`, λ = 10 | none (`migration_rate: 0.0`) |
| `island_large.yaml` | 5 | 40 | `weighted`, λ = 10 | every 10 generations, 10% |

All three use 4 archive inspirations and 2 top-k inspirations. See
[database/database-config.md](./database/database-config.md).

## `task/`: the problem

| File | Example folder | Notes |
|---|---|---|
| `linear_codes.yaml` | `examples/linear_codes/` | a binary linear code of length 50 and dimension 12. Each evaluation is stopped after 300 s. A post-evaluation hook saves the records. Has a `run_fingerprint` |
| `linear_codes_tk.yaml` | `examples/linear_codes_tk/` | the same problem with a toolkit of operations. Uses all three hooks, text feedback and a `run_fingerprint` |
| `circle_packing.yaml` | `examples/circle_packing/` | packing 26 circles in a unit square. No `run_fingerprint` |
| `novelty_generator.yaml` | `examples/novelty_generator/` | novel text art, scored by an LLM judge (Claude Sonnet on Bedrock): each evaluation costs API credits. No `run_fingerprint` |
| `agent_design.yaml` | `examples/agent_design/` | an LLM agent scaffold that solves AIME problems (a US high-school math competition) with `gpt-5.6-luna`, at most 10 queries per problem. Each evaluation costs API credits and needs `OPENAI_API_KEY`. Uses text feedback and a `run_fingerprint` |

Each task sets `exp_name`, a `distributed_job_config`
(`SlurmCondaJobConfig`, with `eval_program_path: shinka/eval_hydra.py`), and
`evo_config.job_type: slurm_conda`, which the local cluster group overrides.
See [task.md](./task.md) and [new-task.md](../new-task.md).

## `cluster/`: where evaluations run

| File | `job_config` | `evo_config.job_type` |
|---|---|---|
| `local.yaml` | `LocalJobConfig`, with `eval_program_path` from the task | `local` |
| `remote.yaml` | `${distributed_job_config}` (the task's Slurm settings) | the task's (`slurm_conda`) |
| `gcp.yaml` | as `remote.yaml`, with `partition: "a3,aisci"` | `slurm_conda` |

See [jobs/job-config.md](./jobs/job-config.md).

## `training/` and `inference/` (`main.py` only)

| File | Sets |
|---|---|
| `training/dpo.yaml` | `training_config`: `google/gemma-3-12b-it`, a training period every 2 generations, LoRA (rank 16, attention projections), bf16, 3 epochs, `max_length: 8192`, `strategy: auto` |
| `inference/single_gpu.yaml` | `vllm_config`: port 8000, `gpu_memory_utilization: 0.9`, `tensor_parallel_size: 1`, `max_model_len: 8K` |
| `inference/single_node.yaml` | as `single_gpu.yaml`, with `tensor_parallel_size: 8` |

`dpo.yaml`'s `model_id` must match the `local-` model of `evo_config.llm_models`:
`tuna_small_budget.yaml` uses the same model. See
[training/dpo-training-config.md](./training/dpo-training-config.md) and
[inference/vllm-config.md](./inference/vllm-config.md).

## `variant/`: ready-made combinations

| Variant | Launcher | Database | Evolution | Task |
|---|---|---|---|---|
| `tuna_linear_codes_example` | `main.py` (its default) | `island_small` | `tuna_small_budget` | `linear_codes` (with `training@_global_: dpo`) |
| `tuna_linear_codes_tk_example` | `main.py` | `island_small` | `tuna_small_budget` | `linear_codes_tk` (with `dpo`) |
| `linear_codes_example` | `shinka_launch` (its default) | `island_small` | `small_budget` | `linear_codes` |
| `linear_codes_tk_example` | `shinka_launch` | `island_small` | `small_budget` | `linear_codes_tk` |
| `circle_packing_example` | `shinka_launch` | `island_large` | `large_budget` | `circle_packing` |
| `novelty_generator_example` | `shinka_launch` | `island_medium` | `medium_budget` | `novelty_generator` |
| `agent_design_example` | `shinka_launch` | `island_small` | `small_budget` | `agent_design`, with `llm_models: ["azure-gpt-4.1-mini"]` |
| `default` | either | the entry point's defaults | the entry point's defaults | the entry point's defaults |

All use the `local` cluster and set `variant_suffix` (`_example`, or
`_default`). With `main.py`, `default` keeps `small_budget` from
`tuna_config.yaml`, which `main.py` refuses: pick a variant that selects
`tuna_small_budget`, or write your own.

## Making your own configuration

### A variant file

Put the settings of a run in a new file in `configs/variant/`. Select the
group files with `override`, and set only what differs after `_self_`:

```yaml
# configs/variant/my_run.yaml
defaults:
  - override /database@_global_: island_small
  - override /evolution@_global_: tuna_small_budget
  - override /task@_global_: linear_codes
  - override /cluster@_global_: local
  - override /training@_global_: dpo
  - override /inference@_global_: single_gpu
  - _self_

variant_suffix: "_my_run"

evo_config:
  num_generations: 40
  llm_models:
    - "local-google/gemma-3-4b-it"
  async_llm_client_config:
    max_parallel_queries: [4]
    min_seconds_between_api_requests: [1]

db_config:
  num_islands: 1

training_config:
  model_id: "google/gemma-3-4b-it"
```

```bash
uv run main.py variant@_global_=my_run
```

Mappings are merged key by key, but **lists are replaced whole**. Setting
`llm_models` replaces the list of the evolution file, so the lists of
`async_llm_client_config` must be set to match, as above. Leave the shared
files in the other folders unchanged: other variants use them. A variant file
in version control records what a run used. The run's `.hydra/config.yaml`
records it too.

[configure.md](../configure.md) walks through writing a variant for a new
run.

### The command line

Any key can be overridden for one run:

```bash
uv run main.py variant@_global_=my_run evo_config.num_generations=2 training_config.evotune.num_generations_per_period=1
uv run main.py variant@_global_=my_run 'evo_config.llm_models=[local-google/gemma-3-4b-it]'
uv run main.py variant@_global_=my_run +vllm_config.extra_args.enable-prefix-caching=false   # + adds a key
uv run main.py variant@_global_=my_run --cfg job     # print the resolved configuration and exit
```

- With `main.py`, a group is selected with its package:
  `variant@_global_=my_run`, `inference@_global_=single_node`. A plain
  `variant=my_run` fails.
- `shinka_launch` adds `@_global_` to `database`, `evolution`, `task`,
  `cluster` and `variant` itself, so `shinka_launch task=circle_packing`
  works there.
- A key that no file sets must be added with `+`.

### Good habits

- **Start with a smoke test**, e.g. `evo_config.num_generations=2` and
  `training_config.evotune.num_generations_per_period=1`, before a long run.
- **Name runs by what differs**, with `variant_suffix` or `run_name`, e.g.
  `_gemma4b_islands1`. Folders named this way are easier to find and compare.
- **Check the resolved configuration** with `--cfg job` after changing
  interpolations or group files.

## See also

- [README.md](./README.md): how the files are merged, and the reference pages.
- [configure.md](../configure.md): a guided setup that writes a variant.
