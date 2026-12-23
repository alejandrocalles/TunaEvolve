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
  model_id: "google/gemma-3-12b-it"                        # the model id, should match the one in the evolution config, but without any "local-" prefix
  base_output_dir: ${output_dir}/dpo_checkpoints           # the directory where the checkpoints are saved; must not already contain checkpoints
  logging_steps: 10                                        # the number of training steps between logging

  evotune:                                                 # parameters specific to the EvoTune algorithm
    _target_: shinka.train.configuration.EvoTuneConfig
    training_enabled: true                                 # whether training is enabled
    num_generations_per_period: 2                          # the number of program generations between each training period

  hyperparameters:                                         # parameters specific to DPO training
    _target_: shinka.train.configuration.DPOHyperparameters
    beta: 0.1
    learning_rate: 5.0e-6
    batch_size: 4
    gradient_accumulation_steps: 2
    epochs: 3
    lr_scheduler: "cosine"
    warmup_ratio: 0.1
    max_length: 2048

  hardware:                                                # parameters related to hardware/precision
    _target_: shinka.train.configuration.HardwareConfig
    fp16: false                                            # whether fp16 should be used
    bf16: true                                             # whether bf16 should be used
    gradient_checkpointing: false                          # recompute activations to save GPU memory (slower)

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
```

- For an explanation on each parameter in the `hyperparameters` entry, see the
[`DPOConfig` documentation](https://huggingface.co/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)
from HuggingFace's `trl` package. Some names differ: `batch_size` is
`per_device_train_batch_size`, `epochs` is `num_train_epochs`, `lr_scheduler` is
`lr_scheduler_type`, and `warmup_ratio` (in [0, 1)) is passed as `warmup_steps`,
which reads a value below 1 as a fraction of the training steps.

- For an explanation on each parameter in the `lora` entry, see the
[`LoraConfig` documentation](https://huggingface.co/docs/peft/en/package_reference/lora)
from HuggingFace's `peft` package.

### 2. Inference Config

Controls the parameters for launching the trained model locally (for inference) using vLLM.
Should be placed in [configs/inference/](../configs/inference/).

```yaml
vllm_config:
  _target_: shinka.vllm.VLLMConfig
  gpu_memory_utilization: 0.9                           # the percentage of GPU memory that should be used by the KV cache
  tensor_parallel_size: 1                               # if greater than 1, enables tensor parallelism
  pipeline_parallel_size: 1                             # if greater than 1, enables pipeline parallelism
  trust_remote_code: false                              # whether to trust custom LLM architectures (usually not necessary)
  dtype: auto                                           # one of [auto, half, float16, bfloat16, float, float32]
  max_model_len: 8K                                     # the maximum context length (prompt + reply), e.g. 8K or 16384
  log_dir: ${output_dir}/vllm_logs                      # the directory where vllm logs should be saved
```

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

