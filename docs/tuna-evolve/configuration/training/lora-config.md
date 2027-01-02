# `LoRAConfig`

LoRA (low-rank adaptation): train small adapter matrices added to some layers
of the model, instead of all its weights. This uses far less GPU memory, and
makes training faster.

| | |
|---|---|
| Class | `shinka.train.configuration.LoRAConfig` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)) |
| YAML key | `training_config.lora` |
| Set in | [`configs/training/dpo.yaml`](../../../../configs/training/dpo.yaml) |
| Read by | `to_peft_config`, which builds a `peft.LoraConfig` for the trainer; the multi-GPU planning and the merging of the adapters ([`shinka/train/dpo.py`](../../../../shinka/train/dpo.py), [`distributed.py`](../../../../shinka/train/distributed.py)) |
| Origin | TunaEvolve |

```yaml
training_config:
  lora:
    _target_: shinka.train.configuration.LoRAConfig
    enabled: true
    r: 16
    alpha: 32
    dropout: 0.05
    target_modules: ["q_proj", "v_proj", "k_proj", "o_proj"]
```

The parameters other than `enabled` are those of
[`peft.LoraConfig`](https://huggingface.co/docs/peft/en/package_reference/lora)
(`alpha` is its `lora_alpha`, `dropout` its `lora_dropout`).

**The adapters are merged after every period.** vLLM serves a full model,
and the next period trains from it. So at the end of each period, the
adapters are merged into the weights, and the full model is saved. Each
period then trains new adapters on the merged model of the previous one, so
the changes of all periods add up. Their total isn't limited to rank `r`.

With LoRA, DPO needs no separate reference model: the reference is the
model without its adapters, so only one copy of the model is in memory.

## Parameters

### `enabled`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `true` |

Train LoRA adapters instead of the whole model. Full fine-tuning needs about
16 bytes per parameter (weights, gradients, optimizer state), plus a
reference model. LoRA needs little more than the weights, about 2 to 3 bytes
per parameter in bfloat16. Keep it on unless the GPUs comfortably fit full
training.

It also changes other choices:

- `distributed.strategy: auto` picks DDP with LoRA, unless the weights take
  more than half a GPU, and FSDP without LoRA (see
  [distributed-config.md](./distributed-config.md#strategy));
- with `hardware.fp16`, the base weights are loaded in float16 with LoRA,
  float32 without it (see [hardware-config.md](./hardware-config.md#precision));
- `distributed.fsdp_config.cpu_ram_efficient_loading` is only allowed with
  LoRA;
- `hyperparameters.precompute_ref_log_probs` isn't supported with FSDP and
  LoRA together.

### `r`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `16` | `16` |

The rank of the adapters: the size of the low-rank update of each adapted
matrix. Higher ranks can learn more, with more memory and parameters; 8 to
64 is common. A period's dataset is small, so a high rank mostly adds
capacity that the data can't use.

### `alpha`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `32` | `32` |

The scaling of the adapters (`lora_alpha`): their update is multiplied by
`alpha / r`. With `alpha = 2 × r`, the common choice, the update is doubled.
Changing `r` without `alpha` changes the effective step size, and so
interacts with `hyperparameters.learning_rate`.

### `dropout`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `0.05` | `0.05` |

The dropout applied to the input of the adapters during training, a
regularization. 0 to 0.1 is common. Slightly higher values can help against
overfitting the small datasets of early periods, especially with several
`epochs`.

### `target_modules`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str]` | `["q_proj", "v_proj"]` | `["q_proj", "v_proj", "k_proj", "o_proj"]` |

The names of the modules that get adapters, matched against the end of each
module's name. The names depend on the architecture: `q_proj`, `k_proj`,
`v_proj` and `o_proj` are the attention projections of Llama-, Gemma-, Qwen-
and Mistral-style models. Add `gate_proj`, `up_proj` and `down_proj` to adapt
the MLPs as well: more capacity, more memory. Check the module names of other
architectures (`print(model)`) before training.

Write it as a list. A plain string such as `all-linear`, which `peft`
accepts, is turned into a list of its characters here, and fails.

### `bias`

| Type | Default | In `configs/` |
|---|---|---|
| `"none" \| "all" \| "lora_only"` | `"none"` | not set |

Which biases are trained: none, all of the model's, or only those of the
adapted modules. Most recent models have no biases in these layers, so it
rarely matters. Keep `none`.

### `task_type`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"CAUSAL_LM"` | not set |

The `peft` task type. TunaEvolve trains causal language models. Keep the
default.

## Checked at start-up

Nothing is checked when the class is created. `peft` checks the values when
the trainer is created, at the first training period. A `target_modules`
entry that matches no module fails there.

## See also

- [hardware-config.md](./hardware-config.md): precision with and without
  LoRA.
- [distributed-config.md](./distributed-config.md): LoRA on several GPUs.
- [dpo-hyperparameters.md](./dpo-hyperparameters.md#learning_rate): learning
  rates for LoRA.
