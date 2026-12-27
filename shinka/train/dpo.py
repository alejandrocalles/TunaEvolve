import gc
import logging
import os
import pathlib
import shutil
import time
from typing import Any, Dict, List, Literal, Optional, Union

import datasets
import peft
import torch
from transformers import AutoProcessor
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer
from .configuration import DPOHyperparameters, HardwareConfig, LoRAConfig, check_fsdp_config, weights_dtype

logger = logging.getLogger(__name__)

# the defaults of FSDP, which `DistributedConfig.fsdp_config` overrides
DEFAULT_FSDP_CONFIG: Dict[str, Any] = {
    "version": 2,
    # gather the full weights on the main process to save them in the
    # Hugging Face format (sharded state dicts can't be served by vLLM)
    "state_dict_type": "FULL_STATE_DICT",
    # wrap each layer that must not be split (`_no_split_modules`), e.g. each decoder layer
    "auto_wrap_policy": "TRANSFORMER_BASED_WRAP",
    "reshard_after_forward": True,
}

# the records of a training period, in its logs folder (by default, its checkpoints folder):
# the metrics of every logged step (the trainer state, saved at the end of training)
TRAINER_STATE_FILE = "trainer_state.json"
# every argument of the trainer, readable (the checkpoints only hold a pickle, `training_args.bin`)
TRAINING_ARGS_FILE = "training_args.json"


def _weights_dtype(hardware_config: HardwareConfig, lora_config: LoRAConfig) -> str:
    """The dtype to load the model weights in (see `weights_dtype`)."""
    dtype = weights_dtype(hardware_config, lora_config)
    if hardware_config.fp16 and not hardware_config.bf16 and not lora_config.enabled:
        logger.warning(
            "fp16 without LoRA: loading the weights in float32 for mixed precision training; "
            "consider bf16 to halve the memory used by the weights"
        )
    return dtype


def _model_init_kwargs(hardware_config: HardwareConfig, lora_config: LoRAConfig) -> Dict[str, Any]:
    """The keyword arguments TRL loads the model with (`from_pretrained`)."""
    # TRL loads the model in float32 unless told otherwise
    kwargs: Dict[str, Any] = {"dtype": _weights_dtype(hardware_config, lora_config)}
    if hardware_config.attn_implementation is not None:
        kwargs["attn_implementation"] = hardware_config.attn_implementation
    return kwargs


def build_training_args(
        checkpoints_dir: str,
        hyperparameters: DPOHyperparameters,
        hardware_config: HardwareConfig,
        lora_config: LoRAConfig,
        logging_steps: int,
        save_epoch_checkpoints: bool = True,
        strategy: Literal["none", "ddp", "fsdp"] = "none",
        per_device_batch_size: Optional[int] = None,
        gradient_accumulation_steps: Optional[int] = None,
        fsdp_config: Optional[Dict[str, Any]] = None,
        use_cpu: bool = False,
    ) -> DPOConfig:
    """The arguments of the DPO trainer.

    Args:
        strategy:
            How the trainer uses several GPUs: "none" for a single process,
            "ddp" or "fsdp" for one process per GPU (launched by `torchrun`).
        per_device_batch_size, gradient_accumulation_steps:
            The batch size of each process and the number of accumulation
            steps; those of `hyperparameters` if unset.
        fsdp_config:
            Options of FSDP that take precedence over `DEFAULT_FSDP_CONFIG`
            (for "fsdp" only).
        use_cpu:
            Train on the CPU, e.g. in tests (`gloo` backend with several processes).
    """
    precompute_ref_log_probs = hyperparameters.precompute_ref_log_probs
    if precompute_ref_log_probs and strategy == "fsdp" and lora_config.enabled:
        # TRL computes the reference log-probs with the PEFT model before
        # FSDP shards it and moves it to the GPUs
        if _is_main_process():
            logger.warning(
                "precompute_ref_log_probs is not supported with FSDP and LoRA: computing the reference "
                "log-probs at every step instead"
            )
        precompute_ref_log_probs = False

    gradient_checkpointing = hardware_config.gradient_checkpointing
    distributed_kwargs: Dict[str, Any] = {}
    if strategy == "fsdp":
        check_fsdp_config(fsdp_config or {}, lora_enabled=lora_config.enabled)
        options = dict(DEFAULT_FSDP_CONFIG)
        if gradient_checkpointing:
            # FSDP's own activation checkpointing avoids the redundant all-gather
            # of `gradient_checkpointing` in the backward pass
            options["activation_checkpointing"] = True
        options.update(fsdp_config or {})
        if options.get("activation_checkpointing"):
            gradient_checkpointing = False
        distributed_kwargs = {"fsdp": True, "fsdp_config": options}

    return DPOConfig(
        output_dir=checkpoints_dir,
        beta=hyperparameters.beta,

        # gradient descent params
        learning_rate=hyperparameters.learning_rate,
        per_device_train_batch_size=per_device_batch_size or hyperparameters.batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps or hyperparameters.gradient_accumulation_steps,
        num_train_epochs=hyperparameters.epochs,
        lr_scheduler_type=hyperparameters.lr_scheduler,
        warmup_steps=hyperparameters.warmup_ratio,
        precompute_ref_log_probs=precompute_ref_log_probs,

        # precision/hardware
        fp16=hardware_config.fp16,
        bf16=hardware_config.bf16,
        model_init_kwargs=_model_init_kwargs(hardware_config, lora_config),
        # TRL enables the input gradients that LoRA needs with gradient checkpointing
        gradient_checkpointing=gradient_checkpointing,
        use_cpu=use_cpu,
        **distributed_kwargs,

        # logging
        logging_steps=logging_steps,
        # resuming training is not supported, so the optimizer state isn't saved
        save_strategy="epoch" if save_epoch_checkpoints else "no",
        save_only_model=True,

        # data pre-processing
        max_length=hyperparameters.max_length,
        remove_unused_columns=False,
    )


def _save_training_args(log_dir: str, training_args: DPOConfig) -> None:
    path = pathlib.Path(log_dir) / TRAINING_ARGS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(training_args.to_json_string())


def _save_trainer_state(log_dir: str, trainer: DPOTrainer) -> None:
    path = pathlib.Path(log_dir) / TRAINER_STATE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    trainer.state.save_to_json(str(path))


def pair_lengths(dataset: datasets.Dataset, processing_class) -> Optional[List[int]]:
    """The number of tokens of each preference pair as the trainer sees it:
    the prompt with the longer of the two replies (chat template included),
    or `None` if they can't be computed."""
    try:
        # what `DPOTrainer` tokenizes the pairs with
        from trl.data_utils import _tokenize
    except ImportError:  # moved in another version of TRL
        logger.warning("Could not import trl.data_utils._tokenize: the lengths of the preference pairs are unknown")
        return None
    lengths = []
    for pair in dataset:
        lengths.append(max(
            len(_tokenize(processing_class, pair["prompt"] + pair["chosen"])["input_ids"]),
            len(_tokenize(processing_class, pair["prompt"] + pair["rejected"])["input_ids"]),
        ))
    return lengths


def trained_pairs_report(train_dataset: datasets.Dataset, max_length: Optional[int]) -> Dict[str, Any]:
    """What the trainer trains on, from its tokenized dataset (`trainer.train_dataset`).

    `DPOTrainer` (TRL 1.20) drops a pair whose prompt alone has `max_length`
    tokens or more, and keeps only the first `max_length` tokens of the
    others (`keep_start`), cutting the end of their replies. It reports
    neither, but by a progress bar.

    Returns:
        `pairs_trained`, `pairs_truncated` (trained, but a reply cut short)
        and, if the pairs have a `generation` column, `generations_trained`.
    """
    pairs_truncated = 0
    if max_length is not None:
        for pair in train_dataset.select_columns(["prompt_ids", "chosen_ids", "rejected_ids"]):
            if len(pair["prompt_ids"]) + max(len(pair["chosen_ids"]), len(pair["rejected_ids"])) > max_length:
                pairs_truncated += 1
    report: Dict[str, Any] = {"pairs_trained": len(train_dataset), "pairs_truncated": pairs_truncated}
    if "generation" in train_dataset.column_names:
        report["generations_trained"] = sorted(set(train_dataset["generation"]))
    return report


def measure_pairs(dataset: datasets.Dataset, model_dir: str) -> Optional[List[int]]:
    """The number of tokens of each preference pair (see `pair_lengths`),
    tokenized like the trainer of `model_dir` does."""
    return pair_lengths(dataset, AutoProcessor.from_pretrained(model_dir))


def _is_main_process() -> bool:
    """Whether this is the main training process (`torchrun` sets `RANK`)."""
    return os.environ.get("RANK", "0") == "0"


def _log_dataset_size(dataset: Union[datasets.Dataset, datasets.IterableDataset]) -> None:
    if isinstance(dataset, datasets.Dataset):
        if len(dataset) == 0:
            raise ValueError("Cannot launch DPO training on an empty preference dataset")
        logger.info(f"DPO training launched with {len(dataset)} preference pairs")
    else:
        logger.info("DPO training launched")


def _release_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def launch_dpo(
        dataset: Union[datasets.Dataset, datasets.IterableDataset],
        model_dir: str,
        checkpoints_dir: str,
        save_dir: str,
        hyperparameters: DPOHyperparameters,
        hardware_config: HardwareConfig,
        lora_config: LoRAConfig,
        logging_steps: int,
        save_epoch_checkpoints: bool = True,
        use_cpu: bool = False,
        log_dir: Optional[str] = None,
    ) -> Dict[str, float]:
    """
    Trains a model using Direct Preference Optimization (DPO) based on the
    database history, in this process.

    With several GPUs visible, the model is split across them (one GPU
    computes at a time); see `shinka.train.distributed` to train with one
    process per GPU instead.

    The trained model is always saved as a full model to `save_dir` (LoRA
    adapters, if any, are merged into the base weights) so that it can be
    served directly by vLLM and used as the base model of the next period.

    Args:
        dataset:
            A non-empty preference dataset as described in https://huggingface.co/docs/trl/main/en/dataset_formats#preference
        model_dir:
            Path to the base model weights.
        checkpoints_dir:
            Path to save the model checkpoints to.
        save_dir:
            Path to save the final model to.
        hyperparameters:
            Hyperparameters specific to DPO training.
        hardware_config:
            Configuration for hardware or precision parameters.
        lora_config:
            Configuration for Low-Rank Adapters.
        logging_steps:
            See `DPOConfig` documentation for the parameter of the same name.
        save_epoch_checkpoints:
            Save a checkpoint at the end of every epoch.
        use_cpu:
            Train on the CPU even if a GPU is available, e.g. in tests.
        log_dir:
            The folder for the records of training (`TRAINER_STATE_FILE`,
            `TRAINING_ARGS_FILE`); `checkpoints_dir` if unset.

    Returns:
        `timings`, the duration of each phase of training in seconds, and
        `pairs`, what the trainer trained on (see `trained_pairs_report`).
    """
    _log_dataset_size(dataset)
    timings: Dict[str, float] = {}
    start = time.perf_counter()

    processor = AutoProcessor.from_pretrained(model_dir)
    logger.info(f"Loading the model weights in {_weights_dtype(hardware_config, lora_config)}")

    training_args = build_training_args(
        checkpoints_dir=checkpoints_dir,
        hyperparameters=hyperparameters,
        hardware_config=hardware_config,
        lora_config=lora_config,
        logging_steps=logging_steps,
        save_epoch_checkpoints=save_epoch_checkpoints,
        use_cpu=use_cpu,
    )
    log_dir = log_dir or checkpoints_dir
    _save_training_args(log_dir, training_args)

    trainer = DPOTrainer(
        model=model_dir,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=lora_config.to_peft_config(),
    )
    timings["setup_s"] = time.perf_counter() - start
    pairs = trained_pairs_report(trainer.train_dataset, training_args.max_length)

    logger.info("Starting DPO training")
    start = time.perf_counter()
    trainer.train()
    timings["train_s"] = time.perf_counter() - start
    _save_trainer_state(log_dir, trainer)

    logger.info(f"Saving model to {save_dir}...")
    start = time.perf_counter()

    if isinstance(trainer.model, peft.PeftModel):
        # vLLM (and the next training period) expect a full model,
        # so merge the adapters into the base weights before saving
        logger.info("Merging LoRA adapters into the base model")
        merged_model = trainer.model.merge_and_unload()
        merged_model.save_pretrained(save_dir)
        del merged_model
    else:
        trainer.save_model(save_dir)
    processor.save_pretrained(save_dir)
    timings["save_s"] = time.perf_counter() - start

    # release GPU memory before the next vLLM server starts
    del trainer
    _release_memory()

    logger.info("Training complete")
    return {"timings": timings, "pairs": pairs}


def train_dpo_distributed(
        dataset_dir: str,
        model_dir: str,
        checkpoints_dir: str,
        save_dir: str,
        hyperparameters: DPOHyperparameters,
        hardware_config: HardwareConfig,
        lora_config: LoRAConfig,
        logging_steps: int,
        strategy: Literal["ddp", "fsdp"],
        per_device_batch_size: int,
        gradient_accumulation_steps: int,
        fsdp_config: Optional[Dict[str, Any]] = None,
        save_epoch_checkpoints: bool = True,
        use_cpu: bool = False,
        log_dir: Optional[str] = None,
    ) -> Optional[Dict[str, float]]:
    """Trains a model with DPO in one of the processes launched by `torchrun`
    (see `shinka.train.worker`), like `launch_dpo` does in a single process.

    Every process trains; then the trained weights are gathered and saved by
    the main process, which finally saves the full model to `save_dir`
    (`finalize_model`), after the other processes have exited.

    Args:
        dataset_dir:
            A preference dataset saved with `Dataset.save_to_disk`. The
            processes share it, and the cache files of precomputed
            reference log-probs are written next to it.
        strategy:
            "ddp" or "fsdp", see `DistributedConfig`.
        per_device_batch_size, gradient_accumulation_steps:
            The batch size of each process and the number of accumulation steps.
        log_dir:
            The folder for the records of training, written by the main
            process; `checkpoints_dir` if unset.
        Other arguments: see `launch_dpo` and `build_training_args`.

    Returns:
        In the main process, the duration of each phase of training and what
        the trainer did with the preference pairs, like `launch_dpo`; `None`
        in the other processes.
    """
    timings: Dict[str, float] = {}
    start = time.perf_counter()

    dataset = datasets.load_from_disk(dataset_dir)
    processor = AutoProcessor.from_pretrained(model_dir)
    training_args = build_training_args(
        checkpoints_dir=checkpoints_dir,
        hyperparameters=hyperparameters,
        hardware_config=hardware_config,
        lora_config=lora_config,
        logging_steps=logging_steps,
        save_epoch_checkpoints=save_epoch_checkpoints,
        strategy=strategy,
        per_device_batch_size=per_device_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        fsdp_config=fsdp_config,
        use_cpu=use_cpu,
    )
    is_main_process = training_args.distributed_state.is_main_process
    log_dir = log_dir or checkpoints_dir
    if is_main_process:
        _save_training_args(log_dir, training_args)
        _log_dataset_size(dataset)
        logger.info(
            f"DPO training with {strategy.upper()} on {training_args.world_size} process(es): "
            f"{per_device_batch_size} pair(s) per process and step, "
            f"{gradient_accumulation_steps} accumulation step(s), weights in "
            f"{_weights_dtype(hardware_config, lora_config)}"
        )

    trainer = DPOTrainer(
        model=model_dir,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=lora_config.to_peft_config(),
    )
    timings["setup_s"] = time.perf_counter() - start
    pairs = None
    if is_main_process:
        pairs = trained_pairs_report(trainer.train_dataset, training_args.max_length)

    logger.info("Starting DPO training")
    start = time.perf_counter()
    trainer.train()
    timings["train_s"] = time.perf_counter() - start

    # With DDP and no LoRA, the weights of every process are the trained model
    # in the dtype it was loaded in: it is saved to `save_dir` as is. Otherwise
    # the adapters are merged, or the weights that FSDP upcast to float32 are
    # cast back, by the main process alone (`finalize_model`).
    saves_final_model = strategy == "ddp" and not lora_config.enabled
    trained_dir = pathlib.Path(checkpoints_dir) / ("adapter" if lora_config.enabled else "trained_model")
    start = time.perf_counter()
    # collective under FSDP: every process takes part in gathering the weights
    trainer.save_model(save_dir if saves_final_model else str(trained_dir))
    if is_main_process:
        _save_trainer_state(log_dir, trainer)
    trainer.accelerator.wait_for_everyone()
    timings["save_s"] = time.perf_counter() - start

    del trainer
    _release_memory()
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()

    if not is_main_process:
        return None

    if saves_final_model:
        processor.save_pretrained(save_dir)
    else:
        start = time.perf_counter()
        finalize_model(
            model_dir=model_dir,
            trained_dir=str(trained_dir),
            save_dir=save_dir,
            lora_enabled=lora_config.enabled,
            weights_dtype=_weights_dtype(hardware_config, lora_config),
        )
        if not lora_config.enabled:
            # a full copy of the model, possibly in float32: only the final model is kept
            shutil.rmtree(trained_dir)
        timings["finalize_s"] = time.perf_counter() - start

    logger.info("Training complete")
    return {"timings": timings, "pairs": pairs}


def finalize_model(
        model_dir: str,
        trained_dir: str,
        save_dir: str,
        lora_enabled: bool,
        weights_dtype: str,
    ) -> None:
    """Saves the trained model to `save_dir` as a full model in `weights_dtype`,
    to be served by vLLM and trained in the next period.

    The model is loaded on the CPU, which has room for it even when it took
    several GPUs to train it, and merging LoRA adapters takes little compute.

    Args:
        model_dir:
            The model that was trained.
        trained_dir:
            The trained LoRA adapters if `lora_enabled`, otherwise the trained model.
        save_dir:
            The folder to save the full model to.
        weights_dtype:
            The dtype the model was loaded in for training, which FSDP may
            have upcast to float32.
    """
    # the architecture TRL trained, e.g. Gemma3ForConditionalGeneration, so
    # that the names of the adapted modules match
    from trl.trainer.utils import create_model_from_path

    # each training process is limited to a share of the CPUs (OMP_NUM_THREADS),
    # but the other processes have exited: use all of them for merging
    num_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
    torch.set_num_threads(max(1, num_cpus))

    if lora_enabled:
        logger.info(f"Merging the LoRA adapters of {trained_dir} into {model_dir}")
        base_model = create_model_from_path(model_dir, dtype=weights_dtype, device_map="cpu")
        model = peft.PeftModel.from_pretrained(base_model, trained_dir).merge_and_unload()
    else:
        logger.info(f"Loading the trained model {trained_dir} in {weights_dtype}")
        model = create_model_from_path(trained_dir, dtype=weights_dtype, device_map="cpu")
    logger.info(f"Saving model to {save_dir}...")
    model.save_pretrained(save_dir)
    AutoProcessor.from_pretrained(model_dir).save_pretrained(save_dir)
    del model
    gc.collect()
