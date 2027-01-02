# Configuration reference

This folder documents every setting of a TunaEvolve run: one page per
configuration class, and one page for each group of settings that belongs to
no class. Each page explains what each parameter does, how it interacts with
the others, and when to change it.

For a guided setup, see [configure.md](../configure.md). For writing a task,
see [new-task.md](../new-task.md). For the files that ship in `configs/`, see
[config-files.md](./config-files.md).

These pages describe runs launched with `uv run main.py`, which uses
`TunaEvolutionRunner`. The ShinkaEvolve launcher (`shinka_launch`, with
`configs/config.yaml`) reads the same classes, but its runner differs in a few
places; those are pointed out where they matter.

## How a configuration is put together

TunaEvolve reads its configuration with [Hydra](https://hydra.cc/docs/intro/).
The entry point, [`configs/tuna_config.yaml`](../../../configs/tuna_config.yaml),
lists a default file for each *config group* (a folder of `configs/`):

```yaml
defaults:
  - _self_
  - database@_global_: island_small       # configs/database/island_small.yaml
  - evolution@_global_: small_budget      # configs/evolution/small_budget.yaml
  - task@_global_: linear_codes           # configs/task/linear_codes.yaml
  - cluster@_global_: local               # configs/cluster/local.yaml
  - training@_global_: dpo                # configs/training/dpo.yaml
  - inference@_global_: single_gpu        # configs/inference/single_gpu.yaml
  - variant@_global_: tuna_linear_codes_example
```

Hydra merges these files into one tree, in this order: a later file overrides
the keys an earlier one sets. `@_global_` means that a file's keys go at the
root of the tree: `configs/database/island_small.yaml` sets `db_config`, not
`database.db_config`. A group doesn't own a key. The task file, for example,
also sets parts of `evo_config` and `job_config`.

The *variant* comes last, and it picks the files of the other groups with
`override`:

```yaml
# configs/variant/tuna_linear_codes_example.yaml
defaults:
  - override /database@_global_: island_small
  - override /evolution@_global_: tuna_small_budget
  - override /task@_global_: linear_codes
  - override /cluster@_global_: local
  - override /training@_global_: dpo
  - _self_

variant_suffix: "_example"
```

Its own keys (after `_self_`) override every other file. This makes the
variant the place for the settings of one run. The shared files in
`configs/database/`, `configs/evolution/` and the other groups stay
unchanged.

The command line comes after everything else:

```bash
uv run main.py variant@_global_=my_variant           # pick a variant (the @_global_ is required)
uv run main.py evo_config.num_generations=2          # override a key
uv run main.py +vllm_config.env.VLLM_LOGGING_LEVEL=DEBUG   # add a key that isn't in the tree yet
uv run main.py variant@_global_=my_variant --cfg job # print the resolved configuration, run nothing
```

From lowest to highest precedence: `tuna_config.yaml` itself (`_self_` is
first), the group files in the order of `defaults`, the variant's own keys,
and then the command line.

### From YAML to Python objects

A mapping with a `_target_` key is turned into an object by
`hydra.utils.instantiate`: `_target_` names the class, and the other keys are
passed to it as keyword arguments. `main.py` instantiates five of them:

```python
job_cfg = hydra.utils.instantiate(cfg.job_config)
db_cfg = hydra.utils.instantiate(cfg.db_config)
evo_cfg = hydra.utils.instantiate(cfg.evo_config)
training_cfg = hydra.utils.instantiate(cfg.training_config)
vllm_cfg = hydra.utils.instantiate(cfg.vllm_config)
```

Nested mappings that have a `_target_` are instantiated too, such as
`training_config.lora`. Some consequences:

- **A key the class doesn't have fails at start-up** with a `TypeError`, so a
  misspelled parameter is caught. A key that a class leaves to a free-form
  dict, like `evo_config.llm_kwargs`, is only checked later, when it's used.
- **Types aren't checked by Hydra.** A string where a list is expected is
  passed as is. Some classes validate their values in `__post_init__`; each
  page lists what is checked.
- **Parameters that aren't set keep the class's default.** The pages list the
  class default and the values the files in `configs/` set, which often
  differ.
- **Nested mappings without `_target_`**, like `llm_kwargs` or
  `vllm_config.env`, reach the class as OmegaConf containers (`DictConfig`,
  `ListConfig`). The classes convert them where it matters.

`???` marks a value that must be set before it is used (`program_path: ???` in
`evaluate_function` is filled in for each evaluation). `${a.b}` is an
interpolation: it takes the value of another key, resolved when it is read.
`${oc.select:a.b,default}` does the same with a fallback. `${now:%Y...}`
gives the current time.

### Where the configuration is saved

- `<output_dir>/.hydra/config.yaml`: the merged configuration, unresolved,
  written by Hydra at each launch. The evaluation jobs read it back (see
  [task.md](./task.md#evaluate_function)).
- `<output_dir>/launches/<NNN>/config.yaml`: the resolved configuration of
  launch `NNN`, first or resumed, never rewritten (see
  [The output folder](../overview.md#the-output-folder)).
- `<output_dir>/experiment_config.yaml`: `evo_config`, `job_config` and
  `db_config` as the runner received them, defaults included, rewritten by
  the runner at each launch. `tuna_status` and `tuna_export` read the
  settings of the run from it.
- The resolved configuration is printed at start-up ("Experiment
  configurations").

## The pages

### The files

[config-files.md](./config-files.md) lists the files in `configs/` (the
entry points, the presets of each group, and the variants) with what each
one sets and which launcher it works with. It also shows how to write a
variant of your own.

### Settings without a class

| Page | Keys |
|---|---|
| [run.md](./run.md) | `verbose`, `results_dir`, `exp_name`, `run_name`, `variant_suffix`, `output_dir`, `hydra.run.dir` |
| [task.md](./task.md) | `evaluate_function`, `distributed_job_config`, `launch_validation_hook`, `task_msg_builder`, `post_evaluation_hook`, and the `evo_config` keys a task sets |

### Configuration classes

| YAML key | Class | Page | Origin |
|---|---|---|---|
| `evo_config` | `shinka.core.EvolutionConfig` | [evolution/evolution-config.md](./evolution/evolution-config.md) | ShinkaEvolve, with TunaEvolve additions |
| `evo_config.async_llm_client_config`, `evo_config.novelty_async_llm_client_config` | `shinka.llm.AsyncClientConfig` | [evolution/async-client-config.md](./evolution/async-client-config.md) | TunaEvolve |
| `db_config` | `shinka.database.DatabaseConfig` | [database/database-config.md](./database/database-config.md) | ShinkaEvolve |
| `job_config`, `distributed_job_config` | `shinka.launch.JobConfig` (base class) | [jobs/job-config.md](./jobs/job-config.md) | ShinkaEvolve |
| | `shinka.launch.LocalJobConfig` | [jobs/local-job-config.md](./jobs/local-job-config.md) | ShinkaEvolve |
| | `shinka.launch.SlurmDockerJobConfig` | [jobs/slurm-docker-job-config.md](./jobs/slurm-docker-job-config.md) | ShinkaEvolve |
| | `shinka.launch.SlurmCondaJobConfig` | [jobs/slurm-conda-job-config.md](./jobs/slurm-conda-job-config.md) | ShinkaEvolve |
| `training_config` | `shinka.train.configuration.DPOTrainingConfig` | [training/dpo-training-config.md](./training/dpo-training-config.md) | TunaEvolve |
| `training_config.evotune` | `EvoTuneConfig` | [training/evotune-config.md](./training/evotune-config.md) | TunaEvolve |
| `training_config.hyperparameters` | `DPOHyperparameters` | [training/dpo-hyperparameters.md](./training/dpo-hyperparameters.md) | TunaEvolve |
| `training_config.hardware` | `HardwareConfig` | [training/hardware-config.md](./training/hardware-config.md) | TunaEvolve |
| `training_config.lora` | `LoRAConfig` | [training/lora-config.md](./training/lora-config.md) | TunaEvolve |
| `training_config.distributed` | `DistributedConfig` | [training/distributed-config.md](./training/distributed-config.md) | TunaEvolve |
| `vllm_config` | `shinka.vllm.VLLMConfig` | [inference/vllm-config.md](./inference/vllm-config.md) | TunaEvolve |

### How the pages are laid out

Each class page starts with a summary: the class, the YAML key, the files in
`configs/` that set it, and the code that reads it. Then comes a minimal
example, followed by the parameters, grouped by topic. Each parameter has:

- a table with its type, the class default, and the values set in
  `configs/` (these apply unless a variant or the command line overrides
  them);
- what it does, how it interacts with other settings, and when to change it.

Each page ends with the errors raised at start-up and links to related pages.

## A run, in one paragraph

This is how the settings fit together. `main.py` evaluates the initial program
(`evo_config.init_program_path`) as generation 0 and copies it to each island
(`db_config.num_islands`). It then alternates *evolution periods* and
*training periods*.

In an evolution period, vLLM serves the current model (`vllm_config`), and the
runner produces `training_config.evotune.num_generations_per_period`
generations. Each generation samples a parent and inspirations from the
database (`db_config`) and builds one prompt. It then asks the models
(`evo_config.llm_models`) for `evo_config.num_branches_per_generation`
patches, each evaluated as a job (`job_config`).

In a training period, vLLM is stopped. Preference pairs are built from the
programs of each generation (`training_config.evotune`), and the model is
trained on them with DPO (`training_config.hyperparameters`, `.hardware`,
`.lora`, `.distributed`). The trained model is served in the next evolution
period. The run ends after `evo_config.num_generations` generations, or
earlier if a safeguard stops it (`evo_config.max_api_cost`,
`evo_config.max_failed_generations`).
