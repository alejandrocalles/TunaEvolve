import gc
import logging
from typing import Union

import datasets
import peft
import torch
from transformers import AutoProcessor
from trl.trainer.dpo_config import DPOConfig
from trl.trainer.dpo_trainer import DPOTrainer
from .configuration import DPOHyperparameters, HardwareConfig, LoRAConfig

logger = logging.getLogger(__name__)


def _weights_dtype(hardware_config: HardwareConfig, lora_config: LoRAConfig) -> str:
    """The dtype to load the model weights in.

    The `fp16`/`bf16` flags of the trainer only enable mixed precision
    (autocast); they don't change the dtype of the weights, which TRL loads
    in float32 by default.
    """
    if hardware_config.bf16:
        return "bfloat16"
    if hardware_config.fp16:
        if lora_config.enabled:
            # the base weights are frozen and PEFT keeps the adapters in float32
            return "float16"
        # fp16 mixed precision needs float32 trainable weights (the gradient
        # scaler refuses to unscale float16 gradients)
        logger.warning(
            "fp16 without LoRA: loading the weights in float32 for mixed precision training; "
            "consider bf16 to halve the memory used by the weights"
        )
    return "float32"


def launch_dpo(
        dataset: Union[datasets.Dataset, datasets.IterableDataset],
        model_dir: str,
        checkpoints_dir: str,
        save_dir: str,
        hyperparameters: DPOHyperparameters,
        hardware_config: HardwareConfig,
        lora_config: LoRAConfig,
        logging_steps: int
    ) -> None:
    """
    Trains a model using Direct Preference Optimization (DPO) based on the database history.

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
    """

    if isinstance(dataset, datasets.Dataset):
        if len(dataset) == 0:
            raise ValueError("Cannot launch DPO training on an empty preference dataset")
        logger.info(f"DPO training launched with {len(dataset)} preference pairs")
    else:
        logger.info("DPO training launched")

    processor = AutoProcessor.from_pretrained(model_dir)
    weights_dtype = _weights_dtype(hardware_config, lora_config)
    logger.info(f"Loading the model weights in {weights_dtype}")

    training_args = DPOConfig(
        output_dir=checkpoints_dir,
        beta=hyperparameters.beta,
        
        # gradient descent params
        learning_rate=hyperparameters.learning_rate,
        per_device_train_batch_size=hyperparameters.batch_size,
        gradient_accumulation_steps=hyperparameters.gradient_accumulation_steps,
        num_train_epochs=hyperparameters.epochs,
        lr_scheduler_type=hyperparameters.lr_scheduler,
        warmup_ratio=hyperparameters.warmup_ratio,
        
        # precision/hardware
        fp16=hardware_config.fp16,
        bf16=hardware_config.bf16,
        # TRL loads the model in float32 unless told otherwise
        model_init_kwargs={"dtype": weights_dtype},
        # TRL enables the input gradients that LoRA needs with gradient checkpointing
        gradient_checkpointing=hardware_config.gradient_checkpointing,

        # logging
        logging_steps=logging_steps,
        save_strategy="epoch",
        
        # data pre-processing
        max_length=hyperparameters.max_length,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model_dir,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        processing_class=processor,
        peft_config=lora_config.to_peft_config(),
    )

    logger.info("Starting DPO training")
    trainer.train()

    logger.info(f"Saving model to {save_dir}...")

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

    # release GPU memory before the next vLLM server starts
    del trainer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    logger.info("Training complete")
