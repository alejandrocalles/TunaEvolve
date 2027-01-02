# `DistributedConfig`

How training uses several GPUs: a single process, DDP (a copy of the model
per GPU), or FSDP (the model sharded across the GPUs), and how the batches are
split between processes.

| | |
|---|---|
| Class | `shinka.train.configuration.DistributedConfig` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)) |
| YAML key | `training_config.distributed` |
| Set in | [`configs/training/dpo.yaml`](../../../../configs/training/dpo.yaml) |
| Read by | `plan_training` and `run_dpo_training` ([`shinka/train/distributed.py`](../../../../shinka/train/distributed.py)), `build_training_args` ([`shinka/train/dpo.py`](../../../../shinka/train/dpo.py)) |
| Origin | TunaEvolve |

```yaml
training_config:
  distributed:
    _target_: shinka.train.configuration.DistributedConfig
    strategy: auto
    num_processes: auto
    keep_global_batch_size: true
    fsdp_config: {}
```

vLLM is stopped during training, so training can use every GPU visible to
`main.py` (see `CUDA_VISIBLE_DEVICES`). Each period logs its plan, e.g.
`Training plan: strategy=ddp (auto: LoRA on several GPUs), processes=4, ...`.
The strategy and number of processes of each period are also in
`period_timings.jsonl`.

With DDP and FSDP, each period runs `torchrun` in a subprocess
(`python -m torch.distributed.run --standalone --nproc-per-node=<n> -m shinka.train.worker <spec>`).
Its output is written to `dpo_worker.log` in the period's log folder, and to
the console. The dataset and the specification of the processes are saved
in `dpo_inputs/` in the period's checkpoints folder. If a process fails, the
error quotes the traceback of the first one that failed. The GPU memory of
training is released when the subprocess exits, before vLLM starts again.

## Parameters

### `strategy`

| Type | Default | In `configs/` |
|---|---|---|
| `"auto" \| "none" \| "ddp" \| "fsdp"` | `"auto"` | `auto` |

| Strategy | How | When |
|---|---|---|
| `none` | A single process. With several GPUs visible, the layers of the model are spread over them, which pools their memory, but only one GPU computes at a time | One GPU |
| `ddp` | One process per GPU, each with a full copy of the model, each training on different pairs. The gradients are averaged at each update | The model and its whole training state fit on one GPU, e.g. LoRA on a 12B model with GPUs of 40 GB or more. The fastest when it fits |
| `fsdp` | One process per GPU (FSDP2), each holding a shard of the weights, gradients and optimizer state, gathered layer by layer when needed | Full fine-tuning, or models too large for one GPU |
| `auto` | `none` with one GPU. With several: `fsdp` without LoRA; with LoRA, `fsdp` if the weights take more than half the memory of the smallest GPU, otherwise `ddp` | Default |

For `auto`, the size of the weights is read from the headers of the model's
safetensors files, in the dtype they are loaded in for training (see
[hardware-config.md](./hardware-config.md#precision)). It is not their size
on disk: a bfloat16 checkpoint loaded in float32 takes twice as much. The
GPUs' memory is read with NVML. If NVML fails, it is unknown, and `auto`
picks `ddp` with LoRA.

`auto` doesn't estimate activations or the DPO reference model. If `ddp`
runs out of memory, set `fsdp`. If `fsdp` is slower than it needs to be for a
small model, set `ddp`.

After training, DDP with full fine-tuning saves the trained model to
`latest/` as it is. In the other cases, the main process finishes the model
once the other processes have exited. With LoRA, it merges the adapters
(kept in `adapter/`) into the base model. With full fine-tuning under FSDP,
it casts the gathered weights, which FSDP may have upcast to float32, back
to their training dtype. It then saves the full model to `latest/`. This is done
on the CPU, so it needs enough CPU RAM for the model.

### `num_processes`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| "auto"` | `"auto"` | `auto` |

The number of training processes for `ddp` and `fsdp`, one per GPU: a
positive integer, or `auto` for every visible GPU. More than the visible GPUs
is refused when the period starts. With `auto` as the strategy, an integer
also decides between `none` (1) and the others. It is ignored with `none`,
which uses one process.

To train on fewer GPUs than vLLM serves on, set this to the number you want.
The processes use the first visible GPUs.

### `keep_global_batch_size`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | `true` |

How `hyperparameters.batch_size` and `gradient_accumulation_steps` apply with
several processes.

- `true`: an update still uses `batch_size × gradient_accumulation_steps`
  pairs, as with one process, split across the processes. Each process gets
  `batch_size × gradient_accumulation_steps / num_processes` pairs per
  update, in batches of at most `batch_size`. With `batch_size: 4`,
  `gradient_accumulation_steps: 2` and 4 GPUs, each process trains on 2
  pairs per update. When the number of processes doesn't divide the global
  batch, it is rounded up, with a warning. Results are comparable whatever
  the number of GPUs.
- `false`: each process uses `batch_size` and `gradient_accumulation_steps`
  as they are. An update then uses `num_processes` times more pairs, so there
  are that many times fewer updates per epoch. With the small datasets of a
  period, this can leave very few updates.

### `fsdp_config`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | `{}` |

Options of FSDP, passed to the `fsdp_config` argument of transformers'
`TrainingArguments`. They are only used with `fsdp`. They take precedence
over TunaEvolve's defaults:

| Option | Default | Why |
|---|---|---|
| `version` | `2` | FSDP2 |
| `state_dict_type` | `FULL_STATE_DICT` | the full weights are gathered to save a model that vLLM can serve |
| `auto_wrap_policy` | `TRANSFORMER_BASED_WRAP` | each decoder layer is a unit of sharding |
| `reshard_after_forward` | `true` | frees the gathered weights after each layer's forward pass |
| `activation_checkpointing` | `true` if `hardware.gradient_checkpointing` | FSDP's checkpointing replaces the trainer's |

```yaml
training_config:
  distributed:
    strategy: fsdp
    fsdp_config:
      cpu_offload: true     # keep parameters and optimizer state in CPU RAM: slower, far less GPU memory
```

**`cpu_ram_efficient_loading` is refused without LoRA.** With it,
transformers loads the weights in the first process only and fills the
others with zeros. Accelerate then sends the first process's weights to the
others for the trained model, but not for the separate reference model of
full fine-tuning. Every process but the first would compute the DPO loss
against a reference model of zeros. With LoRA, the reference is the trained
model without its adapters, so the option is safe.

The options are accepted with or without the `fsdp_` prefix, and booleans as
`true`/`false` or as strings (`"yes"`, `"1"`, ...), as transformers reads
them.

## Checked at start-up

- `strategy` must be one of `auto`, `none`, `ddp`, `fsdp`.
- `num_processes` must be `auto` or a positive integer (a string of digits
  is accepted).
- `fsdp_config` must be a mapping, and may not set
  `cpu_ram_efficient_loading` without LoRA.
- When a period starts, `num_processes` may not exceed the visible GPUs, and
  `ddp` and `fsdp` need at least one.

## See also

- [hardware-config.md](./hardware-config.md): precision and gradient
  checkpointing.
- [dpo-hyperparameters.md](./dpo-hyperparameters.md#batch_size): the batch
  settings this splits.
- [lora-config.md](./lora-config.md): LoRA's effect on the strategy.
