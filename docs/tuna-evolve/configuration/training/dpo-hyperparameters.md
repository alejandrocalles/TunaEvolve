# `DPOHyperparameters`

The hyperparameters of each training period: the DPO loss, the learning rate
and its schedule, the batches, and how long a preference pair may be.

| | |
|---|---|
| Class | `shinka.train.configuration.DPOHyperparameters` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)) |
| YAML key | `training_config.hyperparameters` |
| Set in | [`configs/training/dpo.yaml`](../../../../configs/training/dpo.yaml) |
| Read by | `build_training_args` ([`shinka/train/dpo.py`](../../../../shinka/train/dpo.py)), which passes them to TRL's `DPOConfig`; `plan_training` and `select_pairs_that_fit` ([`shinka/train/distributed.py`](../../../../shinka/train/distributed.py)) |
| Origin | TunaEvolve |

```yaml
training_config:
  hyperparameters:
    _target_: shinka.train.configuration.DPOHyperparameters
    beta: 0.1
    learning_rate: 5.0e-6
    batch_size: 4
    gradient_accumulation_steps: 2
    epochs: 3
    lr_scheduler: "cosine"
    warmup_ratio: 0.1
    max_length: 8192
    precompute_ref_log_probs: true
    drop_long_pairs: true
```

Most of these are arguments of TRL's
[`DPOConfig`](https://huggingface.co/docs/trl/v1.20.0/en/dpo_trainer#trl.DPOConfig)
(TRL 1.20, with transformers 5), some under another name:

| Here | `DPOConfig` / `TrainingArguments` |
|---|---|
| `beta` | `beta` |
| `learning_rate` | `learning_rate` |
| `batch_size` | `per_device_train_batch_size` |
| `gradient_accumulation_steps` | `gradient_accumulation_steps` |
| `epochs` | `num_train_epochs` |
| `lr_scheduler` | `lr_scheduler_type` |
| `warmup_ratio` | `warmup_steps` (a value below 1 is a fraction of the steps) |
| `max_length` | `max_length` |
| `precompute_ref_log_probs` | `precompute_ref_log_probs` |
| `drop_long_pairs` | none: applied by TunaEvolve before training |

The other arguments of the trainer keep TRL's defaults: the sigmoid DPO loss,
the AdamW optimizer, no weight decay. Every argument a period used is in
`training_args.json` in its log folder.

## The loss

### `beta`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `0.1` | `0.1` |

The β of DPO: how strongly the trained model is tied to the reference model,
which is the model at the start of the period (see
[dpo-training-config.md](./dpo-training-config.md#the-life-of-a-run-with-training)).
With a low β (0.01 to 0.05), the model may move further from the reference to
prefer the chosen replies. With a high β (0.3 to 0.5), it moves less.

The reference is reset at every period, so the drift adds up over the run:
β keeps each period's model near the previous period's, not near the base
model. With many periods, the model can end far from the base model even
with a high β.

In `trainer_state.json`, `rewards/margins` and `rewards/accuracies` show
whether the model learns to prefer the chosen replies. They are scaled by β.

## Optimization

### `learning_rate`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `5e-6` | `5.0e-6` |

The peak learning rate. Common values are 5e-7 to 5e-6 for full
fine-tuning, and 1e-5 to 1e-4 with LoRA, whose adapters start at zero. The
default is on the low side for LoRA. Neither range has been measured with
TunaEvolve.

### `lr_scheduler`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"cosine"` | `cosine` |

How the learning rate changes during a period, after the warm-up: any
`lr_scheduler_type` of transformers, e.g. `cosine`, `linear`, `constant`,
`constant_with_warmup`. The schedule starts again at every period, so
`cosine` decays to 0 at the end of each one.

### `warmup_ratio`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `0.1` | `0.1` |

The fraction of a period's steps during which the learning rate rises from 0
to `learning_rate`, in [0, 1). A period is often a few steps: with 10 steps
and `0.1`, one step of warm-up.

### `epochs`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | `3` |

The number of passes over the period's dataset. Without
`evotune.dataset_window`, the dataset holds every earlier generation, so the
earliest pairs are seen `epochs` times in every period. Over a run, they
are trained on far more often than the recent ones. With a window or
small datasets, a few epochs help. With a growing dataset, 1 is often enough.

## Batches

### `batch_size`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `4` | `4` |

The number of preference pairs per step on each GPU, with a single training
process. Each pair is two sequences (chosen and rejected), run through the
trained model and, unless precomputed, the reference model. Memory grows
with `batch_size × max_length`, and, for the logits, with the vocabulary
size. Models with large vocabularies, like Gemma with 262K tokens, need
smaller batches.

With several processes (DDP or FSDP), see
[`keep_global_batch_size`](./distributed-config.md#keep_global_batch_size):
by default, it is lowered so that an update uses the same number of pairs.

### `gradient_accumulation_steps`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `4` | `2` |

The number of steps whose gradients are summed before each update. An update
uses `batch_size × gradient_accumulation_steps` pairs, the *global batch
size*. To save memory, lower `batch_size` and raise this in proportion, and
the updates stay the same.

A period with *n* pairs makes about
`epochs × n / (batch_size × gradient_accumulation_steps)` updates. A global
batch close to *n* makes one update per epoch. Keep it well below the number
of pairs a period has.

## Length

### `max_length`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1024` | `8192` |

The most tokens of a pair the trainer uses: the prompt (system message
included, with the chat template) and the longer of its two replies.
TunaEvolve's prompts hold the parent program and the inspirations, so they
are long. The class default of 1024 drops or cuts almost every pair, so use
the value in `dpo.yaml` or more.

Prompts grow during a run, as programs get longer. A `max_length` that fits
the first generations can exclude every pair of the later ones. Each period
logs a warning with the number of pairs dropped or cut and the length of the
longest. It logs another if no pair of the last evolution period is trained
on. The counts are in `period_timings.jsonl` (`training_pairs`).

- It should be at most `vllm_config.max_model_len`: no prompt and reply that
  vLLM served can be longer than that.
- Memory grows with it, in proportion for activations.
- To keep prompts short, lower the number of inspirations
  (`db_config.num_archive_inspirations`, `num_top_k_inspirations`).

### `drop_long_pairs`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | `true` |

What to do with the pairs longer than `max_length`:

- `true`: drop them before training. This takes one more pass over the
  dataset to measure the pairs with the model's tokenizer.
- `false`: leave them to the trainer. TRL then drops the pairs whose prompt
  alone has `max_length` tokens or more, and cuts the others to fit. It keeps
  the start of the prompt and replies, so DPO compares only the start of the
  two replies. Often they start alike, and the difference is in the part
  that was cut.

Keep `true`: a cut pair teaches a preference between replies that may not
differ. Either way, the pairs that don't fit are reported. If none is left,
the run stops.

## Speed

### `precompute_ref_log_probs`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `true` |

Compute the log-probabilities of the reference model once, before training,
instead of at every step. This saves one forward pass of the reference model
per step after the first epoch, so it helps with `epochs` above 1. It takes
an extra pass over the dataset at the start.

It isn't supported with FSDP and LoRA together, and is turned off with a
warning there.

## Checked at start-up

- `warmup_ratio` must be in [0, 1).
- `batch_size` and `gradient_accumulation_steps` must be at least 1.
- Other values are checked by TRL and transformers when the trainer is
  created, at the first training period.

## See also

- [evotune-config.md](./evotune-config.md): how the pairs are built.
- [distributed-config.md](./distributed-config.md): batches across several
  GPUs.
- [hardware-config.md](./hardware-config.md): memory settings.
