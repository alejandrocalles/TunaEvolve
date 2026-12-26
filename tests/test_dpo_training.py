"""End-to-end tests of DPO training on the CPU, with a tiny random model.

They run the code paths of the launcher: training in this process, and with
two processes launched by `torchrun` (the `gloo` backend on the CPU). FSDP
needs GPUs: on the CPU, Accelerate trains with DDP when FSDP is asked for, so
the "fsdp" tests only cover how the model is saved and finalized. The GPU
paths are covered by the component tests (tests/component/dpo_training.py).
"""
import json
import pathlib

import pytest

from shinka.train.configuration import (
    DPOHyperparameters,
    DPOTrainingConfig,
    DistributedConfig,
    HardwareConfig,
    LoRAConfig,
)
from shinka.train.distributed import INPUTS_DIR, LOG_FILE, PREFERENCE_PAIRS_FILE, SPEC_FILE, run_dpo_training
from shinka.train.dpo import TRAINER_STATE_FILE, TRAINING_ARGS_FILE


def training_config(tmp_path, strategy, lora=True, precompute=True, save_epoch_checkpoints=False, **distributed):
    return DPOTrainingConfig(
        model_id="tiny",
        base_output_dir=str(tmp_path),
        logging_steps=1,
        save_epoch_checkpoints=save_epoch_checkpoints,
        hyperparameters=DPOHyperparameters(
            # large enough steps for the weights to change after a few updates
            learning_rate=1e-2,
            warmup_ratio=0.0,
            batch_size=2,
            gradient_accumulation_steps=2,
            epochs=2,
            max_length=64,
            precompute_ref_log_probs=precompute,
        ),
        hardware=HardwareConfig(fp16=False, bf16=False),
        lora=LoRAConfig(enabled=lora, r=4, alpha=8, target_modules=["q_proj", "v_proj"]),
        distributed=DistributedConfig(strategy=strategy, **distributed),
    )


def q_proj_weight(model_dir):
    from safetensors import safe_open

    path, = pathlib.Path(model_dir).glob("*.safetensors")
    with safe_open(str(path), framework="pt") as f:
        return f.get_tensor("model.layers.0.self_attn.q_proj.weight")


def train(tmp_path, model_dir, dataset, config, num_processes, log_dir=None):
    checkpoints_dir = tmp_path / "checkpoints_for_period_1"
    save_dir = checkpoints_dir / "latest"
    plan, timings = run_dpo_training(
        dataset=dataset,
        model_dir=str(model_dir),
        checkpoints_dir=str(checkpoints_dir),
        save_dir=str(save_dir),
        training_config=config,
        gpu_memory=[0] * num_processes,
        use_cpu=True,
        log_dir=None if log_dir is None else str(log_dir),
    )
    return plan, timings, checkpoints_dir, save_dir


def assert_full_model_saved(save_dir, model_dir):
    import torch

    files = {path.name for path in save_dir.iterdir()}
    assert "config.json" in files and "model.safetensors" in files
    assert "tokenizer.json" in files
    assert "adapter_config.json" not in files
    weight = q_proj_weight(save_dir)
    assert weight.dtype == torch.float32
    assert not torch.equal(weight, q_proj_weight(model_dir)), "the weights didn't change"
    assert json.loads((save_dir / "config.json").read_text()).get("dtype") in (None, "float32")


def assert_trainer_state_saved(checkpoints_dir, updates):
    state = json.loads((checkpoints_dir / TRAINER_STATE_FILE).read_text())
    assert state["global_step"] == updates
    assert any("loss" in entry for entry in state["log_history"])


def test_training_in_this_process(tmp_path, tiny_model_dir, tiny_preference_dataset):
    config = training_config(tmp_path, strategy="auto", save_epoch_checkpoints=True)
    plan, timings, checkpoints_dir, save_dir = train(tmp_path, tiny_model_dir, tiny_preference_dataset, config, 0)
    assert plan.strategy == "none"
    assert set(timings) == {"setup_s", "train_s", "save_s"}
    assert_full_model_saved(save_dir, tiny_model_dir)
    # 8 pairs, 4 per update, 2 epochs
    assert_trainer_state_saved(checkpoints_dir, updates=4)
    checkpoints = sorted(path.name for path in checkpoints_dir.glob("checkpoint-*"))
    assert checkpoints == ["checkpoint-2", "checkpoint-4"]
    # resuming is not supported: no optimizer state
    assert not list(checkpoints_dir.glob("checkpoint-*/optimizer.pt"))
    assert not (checkpoints_dir / INPUTS_DIR).exists()


@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_training_with_ddp(tmp_path, tiny_model_dir, tiny_preference_dataset, lora):
    config = training_config(tmp_path, strategy="ddp", lora=lora)
    plan, timings, checkpoints_dir, save_dir = train(tmp_path, tiny_model_dir, tiny_preference_dataset, config, 2)
    assert (plan.strategy, plan.num_processes) == ("ddp", 2)
    # the global batch of 4 pairs is kept: 2 pairs per process, no accumulation
    assert (plan.batch.per_device_batch_size, plan.batch.gradient_accumulation_steps) == (2, 1)
    assert {"setup_s", "train_s", "save_s", "total_s"} <= set(timings)
    assert ("finalize_s" in timings) == lora
    assert_full_model_saved(save_dir, tiny_model_dir)
    assert_trainer_state_saved(checkpoints_dir, updates=4)
    log = (checkpoints_dir / LOG_FILE).read_text()
    assert "DDP on 2 process(es)" in log
    # the reference log-probs were computed once, in both processes
    assert "Computing reference log probs" in log
    if lora:
        assert (checkpoints_dir / "adapter" / "adapter_config.json").exists()


@pytest.mark.parametrize("lora", [True, False], ids=["lora", "full"])
def test_saving_after_fsdp(tmp_path, tiny_model_dir, tiny_preference_dataset, lora):
    # trained with DDP on the CPU (see the module docstring), saved like with FSDP
    config = training_config(tmp_path, strategy="fsdp", lora=lora)
    plan, timings, checkpoints_dir, save_dir = train(tmp_path, tiny_model_dir, tiny_preference_dataset, config, 2)
    assert plan.strategy == "fsdp"
    assert "finalize_s" in timings
    assert_full_model_saved(save_dir, tiny_model_dir)
    # the intermediate full model is removed, the adapters are kept
    assert not (checkpoints_dir / "trained_model").exists()
    assert (checkpoints_dir / "adapter").exists() == lora


def test_failing_training_raises(tmp_path, tiny_model_dir, tiny_preference_dataset):
    from shinka.train.distributed import DistributedTrainingError

    config = training_config(tmp_path, strategy="ddp")
    with pytest.raises(DistributedTrainingError, match="exited with code") as error:
        train(tmp_path, tmp_path / "no_model_here", tiny_preference_dataset, config, 2)
    # the cause, from the root cause section of torchrun's summary (see `shinka.train.worker`)
    message = str(error.value)
    assert "Root Cause" in message
    assert "OSError" in message and "no_model_here" in message


@pytest.mark.parametrize("strategy, processes", [("none", 0), ("ddp", 2)])
def test_records_go_to_the_log_dir(tmp_path, tiny_model_dir, tiny_preference_dataset, strategy, processes):
    log_dir = tmp_path / "outputs" / "training_logs" / "period_1"
    config = training_config(tmp_path, strategy=strategy)
    plan, _, checkpoints_dir, save_dir = train(
        tmp_path, tiny_model_dir, tiny_preference_dataset, config, processes, log_dir=log_dir
    )
    assert plan.strategy == strategy
    assert_full_model_saved(save_dir, tiny_model_dir)

    records = {TRAINER_STATE_FILE, TRAINING_ARGS_FILE, PREFERENCE_PAIRS_FILE}
    if strategy != "none":
        records |= {LOG_FILE, SPEC_FILE}
    assert {path.name for path in log_dir.iterdir()} == records
    # nothing of them is left with the checkpoints (the specification the processes read stays)
    assert not records & {path.name for path in checkpoints_dir.iterdir()}

    assert_trainer_state_saved(log_dir, updates=4)
    arguments = json.loads((log_dir / TRAINING_ARGS_FILE).read_text())
    assert arguments["beta"] == 0.1 and arguments["output_dir"] == str(checkpoints_dir)
    pairs = [json.loads(line) for line in (log_dir / PREFERENCE_PAIRS_FILE).read_text().splitlines()]
    assert pairs == tiny_preference_dataset.to_list()
