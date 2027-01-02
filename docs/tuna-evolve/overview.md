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

<<<<<<< HEAD
Some models (e.g. Qwen3) reason in a `<think>` block before replying, which
can break the parsing of patches. Start vLLM with a reasoning parser, or turn
thinking off, through `vllm_config.extra_args`. See
[Models that think](./configuration/inference/vllm-config.md#models-that-think)
in the vLLM reference, which also explains why turning thinking off is
recommended for a trained model.
=======
Controls the parameters for the training step of the EvoTune algorithm.
Should be placed in [configs/training/](../configs/training/).

```yaml
training_config:
  _target_: shinka.train.configuration.DPOTrainingConfig
  model_id: "google/gemma-3-12b-it"                        # the model id, should match the one in the evolution config, but without any "local-" prefix (ignored if training is disabled)
  base_output_dir: ${output_dir}/dpo_checkpoints           # the directory where the checkpoints are saved; must not already contain checkpoints
  log_dir: ${output_dir}/training_logs                     # the directory of the (small) records of training, see below; with the checkpoints if removed
  logging_steps: 10                                        # the number of training steps between logging
  save_epoch_checkpoints: true                             # save the model (without optimizer state) at the end of every epoch

  evotune:                                                 # parameters specific to the EvoTune algorithm
    _target_: shinka.train.configuration.EvoTuneConfig
    training_enabled: true                                 # whether training is enabled
    num_generations_per_period: 2                          # the number of program generations between each training period
    dataset_window: null                                   # if set, only train on the pairs of the last N generations
    percentile_threshold_for_chosen_program: null          # if set (in [0, 1]), drop the pairs whose chosen program scores below this percentile

  hyperparameters:                                         # parameters specific to DPO training
    _target_: shinka.train.configuration.DPOHyperparameters
    beta: 0.1
    learning_rate: 5.0e-6
    batch_size: 4
    gradient_accumulation_steps: 2
    epochs: 3
    lr_scheduler: "cosine"
    warmup_ratio: 0.1
    max_length: 8192
    precompute_ref_log_probs: true                         # compute the reference log-probs once, before training, instead of at every step
    drop_long_pairs: true                                  # drop the pairs longer than max_length, rather than train on cut replies

  hardware:                                                # parameters related to hardware/precision
    _target_: shinka.train.configuration.HardwareConfig
    fp16: false                                            # whether fp16 should be used
    bf16: true                                             # whether bf16 should be used
    gradient_checkpointing: false                          # recompute activations to save GPU memory (slower)
    # attn_implementation: sdpa                            # optional: the attention implementation, e.g. sdpa or eager (the model's default if unset)

  lora:                                                    # parameters related to Low-Rank Adaptation
    _target_: shinka.train.configuration.LoRAConfig
    enabled: true
    r: 16
    alpha: 32
    dropout: 0.05
    target_modules:
      - "q_proj"
      - "v_proj"
      - "k_proj"
      - "o_proj"

  distributed:                                             # how training uses several GPUs (see below)
    _target_: shinka.train.configuration.DistributedConfig
    strategy: auto                                         # one of [auto, none, ddp, fsdp]
    num_processes: auto                                    # the number of GPUs for ddp and fsdp, or auto for all the visible ones
    keep_global_batch_size: true                           # keep batch_size * gradient_accumulation_steps pairs per update
    fsdp_config: {}                                        # options of FSDP, e.g. {cpu_offload: true}
```

`fsdp_config.cpu_ram_efficient_loading` is refused without LoRA: the reference
model of DPO would only be loaded in the first process, and the other
processes would train against a reference model of zeros.

- For an explanation on each parameter in the `hyperparameters` entry, see the
[`DPOConfig` documentation](https://huggingface.co/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)
from HuggingFace's `trl` package. Some names differ: `batch_size` is
`per_device_train_batch_size`, `epochs` is `num_train_epochs`, `lr_scheduler` is
`lr_scheduler_type`, and `warmup_ratio` (in [0, 1)) is passed as `warmup_steps`,
which reads a value below 1 as a fraction of the training steps.

- For an explanation on each parameter in the `lora` entry, see the
[`LoraConfig` documentation](https://huggingface.co/docs/peft/en/package_reference/lora)
from HuggingFace's `peft` package.

- The preference dataset of a training period is built from every program
of the database, unless `evotune.dataset_window` limits it to the last N
generations. With `evotune.percentile_threshold_for_chosen_program`, the pairs
whose chosen program scores below that percentile of the scores of the correct
programs (of the window, if set) are dropped. Incorrect programs don't count
in the percentile: their scores (often 0) aren't comparable.

- `max_length` is the most tokens of a preference pair the trainer uses: the
prompt (system message included) and the longer reply. With
`drop_long_pairs: true`, the pairs longer than that are dropped before
training (the dataset is tokenized once more to measure them). With `false`,
the trainer drops those whose prompt alone has `max_length` tokens or more,
and trains on the others with their replies cut to fit: DPO then compares
only the start of the two replies. The prompts grow as evolution goes on
(programs get longer, and the prompt includes other programs as inspiration,
see `num_archive_inspirations` and `num_top_k_inspirations` in the database
configuration), so a `max_length` that fits the first generations can leave
out every pair of the later ones. Each training period logs a warning with
the number of pairs dropped or cut and the length of the longest pair, and
another if it trains on no pair of the last evolution period; the numbers are
in `period_timings.jsonl` (`training_pairs`). If no pair is left, the run
stops, as when no pair can be built.

- `precompute_ref_log_probs` saves a forward pass of the reference model per
step from the second epoch on. It isn't supported with FSDP and LoRA, where
it is turned off with a warning.

#### Training with several GPUs

The vLLM server is stopped during training, so training can use every GPU.
`distributed.strategy` chooses how:

| Strategy | How | When |
|---|---|---|
| `none` | One process. With several GPUs, the layers of the model are split across them: one GPU computes at a time, so this only pools their memory | One GPU |
| `ddp` | One process per GPU, each with a full copy of the model, training on different preference pairs | The model and its training state fit on one GPU, e.g. LoRA on a 12B model with 40 GB GPUs or more |
| `fsdp` | One process per GPU, each holding a shard of the weights, gradients and optimizer state (FSDP2) | Full fine-tuning, or models that don't fit on one GPU |
| `auto` | `none` with one GPU; with several, `fsdp` without LoRA or if the weights take more than half a GPU (in the dtype they are trained in: float32 with neither `bf16` nor `fp16`), otherwise `ddp` | Default |

With `ddp` and `fsdp`, each training period runs `torchrun` in a subprocess,
whose output is written to `dpo_worker.log` in the period's logs folder (see below).
The main process then merges the LoRA adapters (kept in `adapter/`) on the CPU
and saves the full model to `latest/`, like with a single process.

With `keep_global_batch_size: true`, the pairs of an update are split across
the processes: with `batch_size: 4`, `gradient_accumulation_steps: 2` and 4
GPUs, each process trains on 2 pairs per update, and an update still uses 8.
When the number of GPUs doesn't divide `batch_size * gradient_accumulation_steps`,
it is rounded up (with a warning). With `false`, each process uses
`batch_size` and `gradient_accumulation_steps` as they are: N times more pairs
per update, and N times fewer updates.

#### Training logs

`log_dir` holds the records of training, apart from the checkpoints, which
can then live on another filesystem (e.g. a scratch filesystem) without
taking the logs with them:

```
training_logs/
├── period_timings.jsonl      # the duration of each phase of every period (vLLM start-up,
│                             # evolution, dataset, training and its phases), one per line,
│                             # and the preference pairs trained on, dropped or cut short
└── period_01/                # the training of the model of checkpoints_for_period_01, served
    │                         # in evolution period 01 (whose vLLM logs are in vllm_logs/period_01)
    ├── preference_pairs.jsonl  # the preference dataset, one pair per line
    ├── trainer_state.json      # the metrics of every logged step (loss, rewards, accuracies...)
    ├── training_args.json      # every argument of the trainer
    ├── spec.json               # with ddp and fsdp: the plan of the training processes
    └── dpo_worker.log          # with ddp and fsdp: their output
```

Without `log_dir`, these files are kept with the checkpoints:
`period_timings.jsonl` in `base_output_dir`, and the others in each
`checkpoints_for_period_NN`. Like the checkpoints, a `log_dir` with the logs of
a previous run's training periods is refused.

### 2. Inference Config

Controls the parameters for launching the trained model locally (for inference) using vLLM.
Should be placed in [configs/inference/](../configs/inference/).

```yaml
vllm_config:
  _target_: shinka.vllm.VLLMConfig
  host: 127.0.0.1                                       # the address vLLM listens on; 0.0.0.0 to accept connections from other machines
  port: 8000                                            # the port vLLM listens on, or auto to pick a free one at each start-up
  gpu_memory_utilization: 0.9                           # the fraction of GPU memory vLLM may use (vLLM's default if removed)
  tensor_parallel_size: 1                               # if greater than 1, enables tensor parallelism
  pipeline_parallel_size: 1                             # if greater than 1, enables pipeline parallelism
  trust_remote_code: false                              # whether to trust custom LLM architectures (usually not necessary)
  dtype: auto                                           # one of [auto, half, float16, bfloat16, float, float32]
  max_model_len: 8K                                     # the maximum context length (prompt + reply), e.g. 8K or 16384
  extra_args: {}                                        # other flags of `vllm serve` (see below)
  env: {}                                               # environment variables of the vLLM server (see below)
  log_dir: ${output_dir}/vllm_logs                      # the directory where vllm logs should be saved, in a folder per period with training
```

These settings are optional, and left to vLLM when unset:

| Setting | Meaning |
|---|---|
| `api_key_env_name` | The environment variable that holds the key vLLM requires from clients (`VLLM_API_KEY` by default), e.g. set in `.env`. Without it, vLLM requires no key. Worth setting with `host: 0.0.0.0`. The key itself never goes in the configuration |
| `env_values_to_log` | The variables of the environment TunaEvolve runs in (the shell and `.env`) whose values are logged with the server's command, e.g. `[CUDA_VISIBLE_DEVICES]`. The others are logged by name only |
| `seed` | The random seed of sampling (vLLM 0.32 uses 0) |
| `generation_config` | Where default sampling parameters come from: `auto` (the model's `generation_config.json`, vLLM's default), `vllm` (vLLM's own defaults), or a folder with a `generation_config.json`. Parameters of a request, like its temperature, take precedence over both |
| `max_num_seqs` | The maximum number of requests vLLM processes at once |
| `enforce_eager` | `true` to run without CUDA graphs: vLLM starts faster and generates more slowly. The server restarts after every training period, so start-up time adds up |

The clients of `local-` models connect to the server at the `host` and `port`
it was started with.

`extra_args` passes any other flag of
[`vllm serve`](https://docs.vllm.ai/en/latest/configuration/serve_args.html),
by name without the leading dashes. `true` passes the flag alone, `false` its
`--no-` form, a list its items after the flag, and a mapping is passed as JSON.
Flags that are settings above (e.g. `seed`), and the flags TunaEvolve sets
itself (`host`, `port`, `api-key`, `served-model-name`, ...), are refused.

```yaml
vllm_config:
  extra_args:
    enable-prefix-caching: false
    max-num-batched-tokens: 8192
    compilation-config: {cudagraph_capture_sizes: [1, 2, 4, 8]}
  env:
    VLLM_USE_FLASHINFER_SAMPLER: 1                      # true and false are passed as 1 and 0
```

Variables in `env` take precedence over the environment TunaEvolve runs in
(the shell and `.env`), which the server inherits. They are logged, with
their values, in the server's command, and saved with the configuration of
each launch: never put secrets in `env`, put them in `.env`. The variables
inherited from the environment are logged by name only, except those listed
in `env_values_to_log`. On the command line, a key that isn't in the
configuration yet is added with `+`:
`uv run main.py +vllm_config.extra_args.max-num-batched-tokens=8192 +vllm_config.env.VLLM_LOGGING_LEVEL=DEBUG`.

#### Models that think

Some models (e.g. Qwen3) reason in a `<think>` block before replying. Without
a reasoning parser, that block is part of the reply, where it can break the
parsing of patches: a warning is logged when a reply contains `<think>`.

```yaml
vllm_config:
  extra_args:
    reasoning-parser: qwen3                                # returns the reasoning apart from the reply
    default-chat-template-kwargs: {enable_thinking: false} # or: turns thinking off by default
```

With a reasoning parser, the reasoning is stored with the program, in
`metadata["llm_result"]["thought"]`, and isn't part of the reply.
`enable_thinking` only works with chat templates that read it.

**Recommendation (untested):** turn thinking off for a model that is trained.
DPO trains on the stored replies. With a reasoning parser they lack the
reasoning the model generated before them; without one, the reasoning makes
them longer, so they are more often cut off by `max_model_len` or truncated
to the training's `max_length`. Neither effect has been measured.

- For tensor parallelism, if running a single model, it is recommended that the size matches the number of GPUs in the node.
If you have 4 GPUs available, set `tensor_parallel_size: 4`.
- For pipeline parallelism, if running a single model, it is recommended that the size matches the number of nodes.
If you have 2 nodes with 4 GPUs each, set `tensor_parallel_size: 4` and `pipeline_parallel_size: 2`.

For more information on parallelism, refer to the following guides:
- [vLLM Parallelism and Scaling Guide](https://docs.vllm.ai/en/stable/serving/parallelism_scaling/)
- [vLLM Distributed Serving Guide](https://docs.vllm.ai/en/v0.8.0/serving/distributed_serving.html)

### Main configuration file

As mentioned previously, the main configuration file is [configs/tuna\_config.yaml](../configs/tuna_config.yaml),
and has the following structure.

```yaml
defaults:
  - _self_
  - database@_global_: island_small
  - evolution@_global_: small_budget
  - task@_global_: linear_codes
  - cluster@_global_: local
  - training@_global_: dpo
  - inference@_global_: single_gpu
  - variant@_global_: tuna_linear_codes_example

verbose: true
results_dir: results
run_name: ${now:%Y.%m.%d}${now:%H%M%S}

output_dir: ${results_dir}/${exp_name}/${run_name}${variant_suffix}

hydra:
  run:
    dir: ${output_dir}
```

In order to change the core configuration components that will be loaded, you should change the appropriate
entry under `defaults`.
For instance, to load [configs/inference/single\_node.yaml](../configs/inference/single_node.yaml) instead of
[configs/inference/single\_gpu.yaml](../configs/inference/single_gpu.yaml), `inference@_global_: single_gpu`
should be changed to `inference@_global_: single_node`.
>>>>>>> 5f0e489 (Add observability.)

## The output folder

Each run writes to its `output_dir`, `results/<exp_name>/<run_name><variant_suffix>/`:

```
<output_dir>/
├── run_launches.jsonl      # one line per launch, first or resumed: when, where, the code
│                           # version, the packages, the first generation it ran...
├── launches/
│   └── 000/                # the records of launch 0, never rewritten
│       ├── config.yaml     #   the resolved configuration
│       ├── code.patch      #   the uncommitted changes to tracked files, if any
│       ├── untracked/      #   the untracked files git doesn't ignore, if any
│       ├── task/           #   the task's files outside the repository, if any
│       └── code/           #   a copy of the code, with evo_config.copy_source_code
├── .hydra/                 # Hydra's copy of the configuration, unresolved, of the last launch only
├── experiment_config.yaml  # the evolution, job and database configurations
├── evolution_db.sqlite     # the programs and their metadata
├── snapshots/              # copies of the database, with db_config.snapshot_interval_minutes
│   └── evolution_db.<time>.sqlite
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

The output folders of other runs are never taken for code: a folder with a
`.hydra` folder, which Hydra creates in the output folder of every run of
`main.py` and `shinka_launch`, is skipped with a warning, in the repository
and in the tasks' folders. The output folders of runs started without Hydra
(e.g. from a script that builds a runner) have none: keep them out of the
repository, or in a folder git ignores.

A launch runs the generations from its `first_generation` on, so every
program can be attributed to the launch that produced it. The programs written
by the local model have `metadata["model_checkpoint"]`: the training period of
the weights that served them (`null` without training) and their path. It is
the `period` column of `shinka.utils.load_programs_to_df`.

### Snapshots, `tuna_status` and `tuna_export`

The database can be read safely only on the machine that runs the run (it is
in SQLite's WAL mode, which doesn't work across machines, even on a shared
file system). With `db_config.snapshot_interval_minutes`, the runner copies it
at that interval, and at the end of each evolution period and of the run, to
`snapshots/evolution_db.<time>.sqlite` (the time in UTC, e.g.
`20261231T140512Z`). A snapshot is consistent, never changes once written, and
needs no `-wal` or `-shm` file: it can be opened from any machine, e.g. with
`sqlite3 'file:<path>?immutable=1'` or `load_programs_to_df(<path>)`. The
newest `db_config.snapshot_keep` (3) are kept. See `shinka/database/snapshots.py`.

`uv run tuna_status <output_dir>` prints the state of the run from its newest
snapshot: how old the snapshot is, the generations completed and the launch
(from `run_launches.jsonl`), the programs evaluated and correct, the best
program, the estimated cost against `max_api_cost`, the current training
period, then for each model, over its last 40 programs, how many had a patch
applied, how many are correct and their mean score (a model that has quietly
stopped producing anything stands out), the failed evaluations among the last
100 programs by status, and an early stop. The copies of the initial program
on the other islands aren't counted. `--watch <seconds>` prints it again at
that interval, `--json` as one JSON object.

`uv run tuna_export <output_dir>` writes one JSON object per program, in the
order they were added (without the island copies), from the newest snapshot
or the database `--db` names:

| Field | Content |
|---|---|
| `program_id`, `parent_id`, `generation`, `branch_id`, `island_idx`, `timestamp` | Where the program is in the search, and when it was added (seconds since the epoch) |
| `launch` | The launch that evaluated it: the last one whose `first_generation` is at most its generation |
| `patch_type`, `patch_name`, `model_name`, `period` | How it was produced; `period` as in `load_programs_to_df` |
| `correct`, `combined_score`, `public_metrics` | Its evaluation (infinite and NaN values become `null`) |
| `evaluation` | `status` and `error`, from `metadata["evaluation"]` |
| `cost` | Everything it cost: its queries, failed ones included, embeddings, novelty checks and meta-recommendations |
| `code_sha256` | A SHA-256 hash of its code |
| `prompt_sha256` | A hash of the prompt as the DPO dataset holds it (the system message and the first user message): `shinka.database.program_fields.prompt_sha256(row["prompt"])` gives it for a pair of the dataset |
| `first_reply_sha256`, `final_reply_sha256` | Hashes of the first reply, the one DPO trains on, and of the last one, which produced the code; they differ after a failed patch attempt |

The code is added with `--with-code`. The embeddings, the logs of the
evaluation, the private metrics and the full texts of the conversation are
left out: they are in the database. `--improvements` keeps only the programs
that were the best so far when they were added, the history of the best
score.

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
