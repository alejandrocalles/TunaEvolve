from collections.abc import Mapping, Sequence
from typing import Any, Dict, List, Optional, Literal, Union
import dataclasses
import peft


def to_plain(value: Any) -> Any:
    """Converts mappings and sequences (e.g. the `DictConfig` and `ListConfig`
    that Hydra passes for nested values) to plain dicts and lists, recursively,
    so that they can be saved as JSON and passed to other libraries."""
    if isinstance(value, Mapping):
        return {key: to_plain(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return [to_plain(item) for item in value]
    return value


@dataclasses.dataclass
class HardwareConfig:
    """Precision and memory settings of training.

    Attributes:
        fp16:
            Train with fp16 mixed precision.
        bf16:
            Train with bf16 mixed precision (Ampere GPUs or newer).
        gradient_checkpointing:
            Recompute the activations during the backward pass instead of
            storing them, which uses much less GPU memory for slower
            training (roughly 20-30%). With FSDP, FSDP's activation
            checkpointing is used instead.
        attn_implementation:
            The attention implementation of the trained model, e.g. "sdpa",
            "eager" or a Hub kernel such as "kernels-community/flash-attn2";
            the model's default if unset.
        use_kernels:
            Replace some layers of the model with the optimized kernels of the
            Hugging Face Hub (`kernels` package), which are downloaded
            prebuilt. Experimental: kernels may not exist for the installed
            PyTorch and CUDA versions.
    """
    fp16: bool = True
    bf16: bool = False
    gradient_checkpointing: bool = False
    attn_implementation: Optional[str] = None
    use_kernels: bool = False

@dataclasses.dataclass
class LoRAConfig:
    enabled: bool = False
    r: int = 16
    alpha: int = 32
    dropout: float = 0.05
    target_modules: List[str] = dataclasses.field(default_factory=lambda: ["q_proj", "v_proj"])
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: str = "CAUSAL_LM"

    def __post_init__(self):
        self.target_modules = to_plain(self.target_modules)

    def to_peft_config(self) -> Optional[peft.LoraConfig]:
        if not self.enabled:
            return None
        
        return peft.LoraConfig(
            r=self.r,
            lora_alpha=self.alpha,
            lora_dropout=self.dropout,
            target_modules=list(self.target_modules),
            bias=self.bias,
            task_type=self.task_type,
        )

@dataclasses.dataclass
class EvoTuneConfig:
    """Configuration specific to the EvoTune algorithm.

    Attributes:
        training_enabled:
            Indicates whether training is enabled or not. If False,
            evolution will not be interrupted until all generations are
            completed.
        num_generations_per_period:
            The number of generations of programs that must be produced before
            a training period starts.
    """
    training_enabled: bool = True
    num_generations_per_period: int = 3

"""
DPO-specific configuration
"""

@dataclasses.dataclass
class DPOHyperparameters:
    """Hyperparameters of DPO training.

    Attributes:
        batch_size:
            The number of preference pairs per step on each GPU, when
            training on a single GPU or in a single process. With several
            processes (DDP or FSDP), see `DistributedConfig.keep_global_batch_size`.
        gradient_accumulation_steps:
            The number of steps whose gradients are summed before each update.
            With a single process, an update uses
            `batch_size * gradient_accumulation_steps` preference pairs: the
            global batch size.
        precompute_ref_log_probs:
            Compute the log-probabilities of the reference model once, before
            training, instead of at every step of every epoch. Saves a forward
            pass per step after the first epoch. Not supported, and turned off
            with a warning, with FSDP and LoRA.
    """
    beta: float = 0.1
    learning_rate: float= 5e-6
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    epochs: int = 1
    lr_scheduler: str = "cosine"
    warmup_ratio: float = 0.1
    max_length: int = 1024
    precompute_ref_log_probs: bool = False

    def __post_init__(self):
        if not 0 <= self.warmup_ratio < 1:
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"batch_size and gradient_accumulation_steps must be at least 1, "
                f"got {self.batch_size} and {self.gradient_accumulation_steps}"
            )


DISTRIBUTED_STRATEGIES = ("auto", "none", "ddp", "fsdp")


@dataclasses.dataclass
class DistributedConfig:
    """How training uses several GPUs.

    Attributes:
        strategy:
            - "none": a single process, as without this setting. With several
              GPUs visible, the model is split across them (layers on
              different GPUs), which only pools their memory: one GPU
              computes at a time.
            - "ddp": distributed data parallel. One process per GPU, each with
              a full copy of the model, training on different preference pairs.
              The fastest, if the model and its training state fit on one GPU.
            - "fsdp": fully sharded data parallel (FSDP2). One process per GPU,
              each holding a shard of the weights, gradients and optimizer
              state. For models that don't fit on one GPU, or full fine-tuning.
            - "auto": "none" with a single GPU; with several, "fsdp" for full
              fine-tuning (no LoRA) and with LoRA for models whose weights take
              more than half the memory of a GPU, otherwise "ddp".
        num_processes:
            The number of GPUs (one process each) for "ddp" and "fsdp": an
            integer, or "auto" for all the visible GPUs (see
            `CUDA_VISIBLE_DEVICES`).
        keep_global_batch_size:
            With several processes, each step trains on `batch_size` pairs per
            process. If true, the per-process batch size and the gradient
            accumulation steps are reduced so that an update still uses
            `batch_size * gradient_accumulation_steps` pairs, like with one
            process (rounded up, with a warning, when the number of processes
            doesn't divide it). If false, an update uses that many pairs per
            process: fewer, larger updates.
        fsdp_config:
            Options of FSDP, passed to the `fsdp_config` argument of
            `transformers.TrainingArguments` and taking precedence over the
            defaults (FSDP2, full state dict, ...), e.g.
            `{cpu_offload: true}` or `{cpu_ram_efficient_loading: true}`.
    """
    strategy: Literal["auto", "none", "ddp", "fsdp"] = "auto"
    num_processes: Union[int, str] = "auto"
    keep_global_batch_size: bool = True
    fsdp_config: Dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self):
        if self.strategy not in DISTRIBUTED_STRATEGIES:
            raise ValueError(f"strategy must be one of {DISTRIBUTED_STRATEGIES}, got {self.strategy!r}")
        if isinstance(self.num_processes, str) and self.num_processes.isdigit():
            self.num_processes = int(self.num_processes)
        if self.num_processes != "auto" and (
            not isinstance(self.num_processes, int) or isinstance(self.num_processes, bool) or self.num_processes < 1
        ):
            raise ValueError(f"num_processes must be 'auto' or a positive integer, got {self.num_processes!r}")
        self.fsdp_config = to_plain(self.fsdp_config or {})
        if not isinstance(self.fsdp_config, dict):
            raise ValueError(f"fsdp_config must be a mapping, got {self.fsdp_config!r}")

@dataclasses.dataclass
class DPOTrainingConfig:
    """Configuration of the training periods.

    Attributes:
        save_epoch_checkpoints:
            Save a checkpoint of the model (without the optimizer state:
            resuming is not supported) at the end of every epoch, besides the
            final model. Saving takes time with large models, especially
            without LoRA.
    """
    model_id: str
    base_output_dir: str
    logging_steps: int = 10
    save_epoch_checkpoints: bool = True

    evotune: EvoTuneConfig = dataclasses.field(default_factory=EvoTuneConfig)
    hardware: HardwareConfig = dataclasses.field(default_factory=HardwareConfig)
    hyperparameters: DPOHyperparameters = dataclasses.field(default_factory=DPOHyperparameters)
    lora: LoRAConfig = dataclasses.field(default_factory=LoRAConfig)
    distributed: DistributedConfig = dataclasses.field(default_factory=DistributedConfig)
