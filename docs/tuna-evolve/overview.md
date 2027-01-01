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

**Note**: this section is intended to be complementary to the ShinkaEvolve
documentation. If something seems confusing, consider referring to the
[README](../README.md) and the
[configuration guide](./configuration.md). Since this project uses
Hydra for structuring configuration files, you might find the
[Hydra documentation](https://hydra.cc/docs/intro/) useful as well.

The main configuration file for TunaEvolve is no longer [configs/config.yaml](../configs/config.yaml),
but [configs/tuna\_config.yaml](../configs/tuna_config.yaml).

TunaEvolve adds two core configuration components: inference and training.

### 1. Training Config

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
| `api_key` | The key vLLM requires from clients. Prefer `VLLM_API_KEY` in `.env`, which is used when `api_key` is unset: the configuration is printed and saved with the run. Worth setting with `host: 0.0.0.0` |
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
(the shell and `.env`). On the command line, a key that isn't in the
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

A task config may define three optional hooks, which both `main.py` and
`shinka_launch` call. Each is a Python function named by `_target_`, like
`evaluate_function`, and its other keys are passed as keyword arguments.

| Key | Called | Contract |
|---|---|---|
| `launch_validation_hook` | once, at launch, first | raises an exception to refuse the launch |
| `task_msg_builder` | once, at launch, after the validation | returns the system message; set `evo_config.task_sys_msg: null` |
| `post_evaluation_hook` | after each evaluated program is stored | receives `program` (a copy) and `results_dir`; can't change the run: its exceptions are only logged. It blocks the runner, so keep it quick |

```yaml
launch_validation_hook:
  _target_: examples.linear_codes_tk.task.validate_launch
  budget_seconds: ${evaluate_function.budget_seconds}
  eval_seeds: ${evaluate_function.eval_seeds}
  job_time: ${oc.select:job_config.time,null}
post_evaluation_hook:
  _target_: examples.linear_codes.records.save_record
  records_dir: ${output_dir}/records
  best_known_distance: 18
```

See [configs/task/linear\_codes\_tk.yaml](../../configs/task/linear_codes_tk.yaml), which uses all three.
