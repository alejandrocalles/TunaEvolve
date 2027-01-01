# TunaEvolve

ShinkaEvolve with Reinforcement Learning Fine-Tuning.

## Requirements

- Linux on x86_64.
- An NVIDIA GPU with compute capability 7.5 or newer (e.g. T4, A100, L4, H100).
- An NVIDIA driver that supports CUDA 12: version 525.60.13 or newer, 575 or newer recommended.
  You don't need to install the CUDA Toolkit: `uv sync` installs the CUDA libraries that PyTorch and vLLM need.
- [`uv`](https://docs.astral.sh/uv/getting-started/installation/).

If something related to CUDA or the GPUs doesn't work, see [Troubleshooting](./troubleshooting.md).

## Quickstart

Before setting up this project, you should
[install `uv`](https://docs.astral.sh/uv/getting-started/installation/)
if you haven't installed it yet.

```bash
# Clone this repository in the directory of your choice
git clone https://github.com/alejandrocalles/TunaEvolve.git
cd TunaEvolve

# `uv` will create the environment and install the dependencies
uv sync

# Check that the NVIDIA driver and GPUs can be used
uv run tuna_doctor

# Run the main program using `uv run`
uv run main.py

# You can also run the ShinkaEvolve scripts using `uv run`
uv run shinka_launch [args...]
uv run shinka_visualize [args...]
```

## Configuration

TunaEvolve is configured with [Hydra](https://hydra.cc/docs/intro/). Its
entry point is [configs/tuna\_config.yaml](../../configs/tuna_config.yaml),
not ShinkaEvolve's `configs/config.yaml`. It picks one file from each folder
of [configs/](../../configs/), then a *variant* that holds the settings of a
run. TunaEvolve adds two groups to ShinkaEvolve's: `training/` and
`inference/`.

| Group | Key | What it sets | Reference |
|---|---|---|---|
| `evolution/` | `evo_config` | generations, branches, models, patches, safeguards | [evolution-config.md](./configuration/evolution/evolution-config.md) |
| `database/` | `db_config` | islands, archive, parent selection | [database-config.md](./configuration/database/database-config.md) |
| `task/` | `evaluate_function`, hooks, parts of `evo_config` | the problem and its evaluation | [task.md](./configuration/task.md) |
| `cluster/` | `job_config` | where evaluations run | [job-config.md](./configuration/jobs/job-config.md) |
| `training/` | `training_config` | the EvoTune training periods (DPO) | [dpo-training-config.md](./configuration/training/dpo-training-config.md) |
| `inference/` | `vllm_config` | the vLLM server of the local model | [vllm-config.md](./configuration/inference/vllm-config.md) |
| `variant/` | any | the settings of one run | [config-files.md](./configuration/config-files.md#making-your-own-configuration) |

- To set up a run step by step, ask Claude to walk you through
  [configure.md](./configure.md).
- For what each setting does, see the
  [configuration reference](./configuration/README.md): a page per
  configuration class, with every parameter.
- For the files that ship in `configs/` and which launcher each works with,
  see [config-files.md](./configuration/config-files.md).

### Models that think

Some models (e.g. Qwen3) reason in a `<think>` block before replying, which
can break the parsing of patches. Start vLLM with a reasoning parser, or turn
thinking off, through `vllm_config.extra_args`. See
[Models that think](./configuration/inference/vllm-config.md#models-that-think)
in the vLLM reference, which also explains why turning thinking off is
recommended for a trained model.

## The output folder

Each run writes to its `output_dir`, `results/<exp_name>/<run_name><variant_suffix>/`:

```
<output_dir>/
├── run_launches.jsonl      # one line per launch, first or resumed: when, where, the code
│                           # version, the packages, the first generation it ran...
├── launches/
│   └── 000/                # the records of launch 0, never rewritten
│       ├── config.yaml     #   the resolved configuration (API keys redacted)
│       ├── code.patch      #   the uncommitted changes to tracked files, if any
│       ├── untracked/      #   the untracked files git doesn't ignore, if any
│       ├── task/           #   the task's files outside the repository, if any
│       └── code/           #   a copy of the code, with evo_config.copy_source_code
├── .hydra/                 # Hydra's copy of the configuration, unresolved, of the last launch only
├── experiment_config.yaml  # the evolution, job and database configurations
├── evolution_db.sqlite     # the programs and their metadata
├── evolution_run.log
├── gen_<g>_branch_<b>/     # a program, its evaluation and its results
├── best/                   # a copy of the folder of the best program
├── meta_memory.json
├── records/                # the linear codes tasks: checked codes that reach the best
│   └── disagreements/      #   known distance, and those the check disagrees with
├── vllm_logs/
├── training_logs/          # see "Training logs" above
├── dpo_checkpoints/        # the checkpoints of the training periods
└── budget_stop.json        # or breaker_stop.json, if a safeguard stopped the run
```

Each launch is recorded in `run_launches.jsonl` and `launches/<NNN>/` (see
`shinka/core/provenance.py`). Its `code_version` is equal for two launches
only if their code was the same:

- `git:<commit>` for a clean checkout, plus `+dirty:<hash>` if there are
  uncommitted changes. The hash covers `code.patch` and the untracked files,
  so the exact code can be rebuilt from the commit: `git checkout <commit>`,
  `git apply code.patch`, then copy `untracked/` back.
- `source:<hash>` without git (no repository, or no `git` command), a hash of
  the copy of the code in `code/`, which is then always made.
- `+task:<hash>` if some of the task's files (the initial program, the
  evaluation program, the modules of `evaluate_function` and of the task
  hooks) are outside the repository: they are copied to `task/`.

A launch runs the generations from its `first_generation` on, so every
program can be attributed to the launch that produced it. The programs written
by the local model have `metadata["model_checkpoint"]`: the training period of
the weights that served them (`null` without training) and their path. It is
the `period` column of `shinka.utils.load_programs_to_df`.

## Guidelines for writing tasks

To minimize failed patch attempts, try to keep the model within what the evaluation
environment provides and ensure that this environment is sufficient for the task.
In particular,

- your initial program should import everything the evolved code may use,
preferably outside of the evolve code, including modules or libraries
that are not used in the initial program.
- your system message (`task_sys_msg`) should state that these imports are
available and that no other imports are allowed.

See the `spread_points` toy task in
[tests/component/fixtures/tasks/](../../tests/component/fixtures/tasks/) for an example.

### Task hooks

A task config may define three optional hooks: `launch_validation_hook` (checks
at launch), `task_msg_builder` (builds the system message in Python) and
`post_evaluation_hook` (observes each evaluated program). See
[Hooks](./configuration/task.md#hooks) in the task reference.
