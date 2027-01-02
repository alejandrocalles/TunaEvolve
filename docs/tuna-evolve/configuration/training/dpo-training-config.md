# `DPOTrainingConfig`

The training periods of EvoTune: which model is trained, where its
checkpoints and records go, and, through its five parts, when and how it is
trained.

| | |
|---|---|
| Class | `shinka.train.configuration.DPOTrainingConfig` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)) |
| YAML key | `training_config` |
| Set in | [`configs/training/dpo.yaml`](../../../../configs/training/dpo.yaml) |
| Read by | `TunaEvolveLauncher` ([`shinka/train/launcher.py`](../../../../shinka/train/launcher.py)), `run_dpo_training` ([`shinka/train/distributed.py`](../../../../shinka/train/distributed.py)), `shinka/train/dpo.py` |
| Origin | TunaEvolve |

```yaml
training_config:
  _target_: shinka.train.configuration.DPOTrainingConfig
  model_id: "google/gemma-3-12b-it"
  base_output_dir: ${output_dir}/dpo_checkpoints
  log_dir: ${output_dir}/training_logs
  logging_steps: 10
  save_epoch_checkpoints: true
  evotune: {_target_: shinka.train.configuration.EvoTuneConfig, ...}
  hyperparameters: {_target_: shinka.train.configuration.DPOHyperparameters, ...}
  hardware: {_target_: shinka.train.configuration.HardwareConfig, ...}
  lora: {_target_: shinka.train.configuration.LoRAConfig, ...}
  distributed: {_target_: shinka.train.configuration.DistributedConfig, ...}
```

## The parts

| Key | Class | What it sets |
|---|---|---|
| `evotune` | [`EvoTuneConfig`](./evotune-config.md) | whether to train, how often, and which pairs make the dataset |
| `hyperparameters` | [`DPOHyperparameters`](./dpo-hyperparameters.md) | the DPO loss, the optimizer, the batches and the length of the pairs |
| `hardware` | [`HardwareConfig`](./hardware-config.md) | precision, gradient checkpointing, attention |
| `lora` | [`LoRAConfig`](./lora-config.md) | LoRA adapters instead of full fine-tuning |
| `distributed` | [`DistributedConfig`](./distributed-config.md) | how several GPUs are used |

Each part keeps its class's defaults if left out. In YAML, give each part
its `_target_`, as `dpo.yaml` does. Without it, Hydra passes the mapping as
it is instead of an object. The class's defaults and checks then don't
apply, and training fails where it needs the object's methods.

## The life of a run with training

1. Before generation 0, the launcher checks that `base_output_dir` and
   `log_dir` hold nothing from a previous run. It downloads `model_id`, if it
   is a Hugging Face id, and copies it to
   `<base_output_dir>/checkpoints_for_period_0/latest/`.
2. **Evolution period *p*:** vLLM serves `checkpoints_for_period_<p>/latest`
   under the name `model_id`, so `local-<model_id>` queries the current model.
   The runner produces `evotune.num_generations_per_period` generations.
3. **Training period *p*+1:** vLLM is stopped. The preference pairs are built
   from the database, and the model of period *p* is trained with DPO. The
   result, a full model with any LoRA adapters merged, is saved to
   `checkpoints_for_period_<p+1>/latest`.
4. The launcher repeats 2 and 3 until `evo_config.num_generations`
   generations are done. The last evolution period isn't followed by
   training.

The model of each period starts from the previous period's model, not from
the base model. The DPO *reference model* is that starting model too, so
each period keeps the model close to the previous one, not to the original.

## Parameters

### `model_id`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | none (required) | `google/gemma-3-12b-it` |

The model to train: a Hugging Face id, or a local folder with the model in
Hugging Face format. It must be one of the models of `evo_config.llm_models`,
written there as `local-<model_id>`. No other `local-` model may be used.
Both are checked before generation 0, with an error like "The trained model
id was ..., but it was not found in the list of model names (as
local-...)". Ignored when `evotune.training_enabled` is `false`.

- A Hugging Face id is downloaded to the Hugging Face cache first. Only the
  formats that `transformers` and vLLM load are kept (safetensors, or `.bin`
  when there are no safetensors). Gated models (Gemma, Llama) need `HF_TOKEN`
  and the license accepted on Hugging Face.
- The model is copied, not linked, into period 0's folder, and each training
  period saves a full model. Plan the disk for
  `(number of training periods + 1) × the model's size`, plus the epoch
  checkpoints.
- The architecture must be supported by `transformers` (for training),
  by vLLM (for serving) and, with LoRA, by `peft`.

### `base_output_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | none (required) | `${output_dir}/dpo_checkpoints` |

The folder of the models and checkpoints:

```
dpo_checkpoints/
├── checkpoints_for_period_0/
│   └── latest/                  # the base model, served in evolution period 0
├── checkpoints_for_period_1/
│   ├── latest/                  # the model trained in training period 1, served in evolution period 1
│   ├── checkpoint-<step>/       # with save_epoch_checkpoints: the end of each epoch
│   ├── dpo_inputs/              # with DDP or FSDP: the dataset and spec.json of the training processes
│   └── adapter/                 # with DDP or FSDP and LoRA: the trained adapters, before merging
└── ...
```

The period numbers are zero-padded to the width of the last one
(`period_01` with 10 periods or more).

**`main.py` refuses to start** if the folder already has a
`checkpoints_for_period_*` folder: training always starts again from period
0 and would overwrite it. So a run with training can't be resumed. Move or
delete the old checkpoints, or change the folder.

The folder can be on a different filesystem from the rest of the run, e.g. a
large scratch space. Set `log_dir` too, to keep the small records with the
run.

### `log_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | `${output_dir}/training_logs` |

The folder of the records of training, which are small and worth keeping:

```
training_logs/
├── period_timings.jsonl         # one line per period: durations of each phase, strategy, pairs trained/dropped/truncated
└── period_1/                    # the training of the model of checkpoints_for_period_1
    ├── preference_pairs.jsonl   # every pair built, before the long ones are dropped
    ├── trainer_state.json       # the metrics of each logged step (loss, rewards, accuracies)
    ├── training_args.json       # every argument of the trainer
    ├── spec.json                # with DDP or FSDP: the plan of the training processes
    └── dpo_worker.log           # with DDP or FSDP: their output
```

With `null`, `period_timings.jsonl` goes to `base_output_dir` and the other
files to each `checkpoints_for_period_<p>`. As with the checkpoints, a
`log_dir` with the records of a previous run's training periods is refused.

### `logging_steps`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `10` | `10` |

The number of optimizer steps between two entries of the training log (in
`trainer_state.json` and the console). A period's dataset is often small: a
few dozen pairs with a global batch of 8 is a handful of steps. With fewer
steps than `logging_steps`, only the summary of the period is logged. Use `1`
to see every step of small datasets.

### `save_epoch_checkpoints`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | `true` |

Save a checkpoint at the end of every epoch (`checkpoint-<step>/`) besides
the final model, without the optimizer state: training can't be resumed from
it. With LoRA, a checkpoint holds the adapters. Without LoRA, it's a full
model, which takes time and disk with large models. Turn it off if you only
need the final model of each period.

## Checked at start-up

- `model_id` and `base_output_dir` are required.
- `distributed.fsdp_config` may not set `cpu_ram_efficient_loading` without
  LoRA (see [distributed-config.md](./distributed-config.md#fsdp_config)).
- The parts check their own values (see their pages).
- `model_id` must be the only `local-` model of `evo_config.llm_models`, and
  `base_output_dir` and `log_dir` must be free of a previous run's training.
  These two are checked by `main.py` before the runner is built, so a refused
  launch adds nothing to the run's folder but Hydra's `.hydra/`.

## See also

- [evotune-config.md](./evotune-config.md): when training happens and what it
  trains on.
- [vllm-config.md](../inference/vllm-config.md): how each period's model is
  served.
