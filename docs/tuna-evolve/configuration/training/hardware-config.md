# `HardwareConfig`

Precision and memory settings of training: the dtype the model is loaded and
trained in, whether activations are recomputed to save memory, and the
attention implementation.

| | |
|---|---|
| Class | `shinka.train.configuration.HardwareConfig` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)) |
| YAML key | `training_config.hardware` |
| Set in | [`configs/training/dpo.yaml`](../../../../configs/training/dpo.yaml) |
| Read by | `build_training_args` and `_model_init_kwargs` ([`shinka/train/dpo.py`](../../../../shinka/train/dpo.py)); `weights_dtype` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)), used to plan multi-GPU training |
| Origin | TunaEvolve |

```yaml
training_config:
  hardware:
    _target_: shinka.train.configuration.HardwareConfig
    fp16: false
    bf16: true
    gradient_checkpointing: false
    # attn_implementation: sdpa
```

## Precision

`fp16` and `bf16` turn on *mixed precision*: the trainer computes in 16 bits
where it is safe (autocast). On their own, they don't change the dtype of
the weights, which TRL loads in float32 unless told otherwise. TunaEvolve
chooses the dtype of the weights from these flags and LoRA:

| `bf16` | `fp16` | LoRA | Weights loaded in | Why |
|---|---|---|---|---|
| `true` | any | any | bfloat16 | the weights are trained in bfloat16 |
| `false` | `true` | on | float16 | the base weights are frozen, and PEFT keeps the adapters in float32 |
| `false` | `true` | off | float32 | fp16 mixed precision needs float32 trainable weights; a warning suggests bf16 |
| `false` | `false` | any | float32 | full precision |

The dtype matters beyond speed:

- **GPU memory.** float32 weights take twice the memory of bfloat16 ones.
- **The multi-GPU plan.** `distributed.strategy: auto` compares the size of
  the weights *in this dtype* with the GPUs' memory (see
  [distributed-config.md](./distributed-config.md#strategy)).
- **The saved model.** Each period saves the trained model in this dtype.
  float32 doubles the disk used by each period, and the model that vLLM
  loads next.

### `bf16`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `true` |

Train with bf16 mixed precision, with the weights in bfloat16. It needs GPUs
of compute capability 8.0 or newer (Ampere: A100, RTX 30xx, and newer). Use
it whenever the GPUs support it. Most recent models are published in
bfloat16.

### `fp16`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | `false` |

Train with fp16 mixed precision, for GPUs without bf16 (V100, T4, RTX 20xx).
Without LoRA, the weights are then loaded in float32, as the table shows.

**Set exactly one of `bf16` and `fp16` to true.** The class defaults to
`fp16: true`, so a configuration that sets `bf16: true` without
`fp16: false` asks for both.

## Memory

### `gradient_checkpointing`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `false` |

Recompute the activations during the backward pass instead of storing them.
This uses much less GPU memory, and training is slower, typically by 20 to
30%. Turn it on when a period runs out of memory, before lowering
`batch_size` to 1 or shortening `max_length`.

With FSDP, FSDP's own activation checkpointing is used instead, which avoids
gathering the weights once more in the backward pass. An explicit
`activation_checkpointing` in `distributed.fsdp_config` takes precedence.

### `attn_implementation`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | not set |

The attention implementation of the trained model, passed to
`from_pretrained`: e.g. `sdpa` (PyTorch's scaled dot-product attention),
`eager` (plain PyTorch), or `flash_attention_2` (needs the `flash-attn`
package, which isn't a dependency of TunaEvolve). With `null`, the model
picks its default, usually `sdpa`.

Set it when a model's documentation recommends an implementation for
training, or to work around an error of the default one. It only affects
training: vLLM chooses its own attention backend.

## Checked at start-up

Nothing is checked when the class is created. The trainer checks the
combination of flags and the GPU's support when it is created, at the first
training period.

## See also

- [lora-config.md](./lora-config.md): LoRA changes which dtype is used.
- [distributed-config.md](./distributed-config.md): sharding the model when
  it doesn't fit on one GPU.
- [dpo-hyperparameters.md](./dpo-hyperparameters.md#batch_size): the other
  settings that drive memory.
