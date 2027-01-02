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
