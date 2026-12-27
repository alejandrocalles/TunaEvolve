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


def training_config(
    tmp_path, strategy, lora=True, precompute=True, save_epoch_checkpoints=False, drop_long_pairs=True, **distributed
):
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
            drop_long_pairs=drop_long_pairs,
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
    plan, report = run_dpo_training(
        dataset=dataset,
        model_dir=str(model_dir),
        checkpoints_dir=str(checkpoints_dir),
        save_dir=str(save_dir),
        training_config=config,
        gpu_memory=[0] * num_processes,
        use_cpu=True,
        log_dir=None if log_dir is None else str(log_dir),
    )
    return plan, report, checkpoints_dir, save_dir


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


def assert_every_pair_trained(report, dataset):
    assert report.pairs["pairs"] == report.pairs["pairs_trained"] == len(dataset)
    assert report.pairs["pairs_dropped"] == report.pairs["pairs_truncated"] == 0
    assert report.pairs["max_length"] == 64 and 0 < report.pairs["longest_pair_tokens"] <= 64


def assert_trainer_state_saved(checkpoints_dir, updates):
    state = json.loads((checkpoints_dir / TRAINER_STATE_FILE).read_text())
    assert state["global_step"] == updates
    assert any("loss" in entry for entry in state["log_history"])


def test_training_in_this_process(tmp_path, tiny_model_dir, tiny_preference_dataset):
    config = training_config(tmp_path, strategy="auto", save_epoch_checkpoints=True)
    plan, report, checkpoints_dir, save_dir = train(tmp_path, tiny_model_dir, tiny_preference_dataset, config, 0)
    assert plan.strategy == "none"
    assert set(report.timings) == {"measure_pairs_s", "setup_s", "train_s", "save_s"}
    assert_every_pair_trained(report, tiny_preference_dataset)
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
    plan, report, checkpoints_dir, save_dir = train(tmp_path, tiny_model_dir, tiny_preference_dataset, config, 2)
    timings = report.timings
    assert_every_pair_trained(report, tiny_preference_dataset)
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
    plan, report, checkpoints_dir, save_dir = train(tmp_path, tiny_model_dir, tiny_preference_dataset, config, 2)
    assert plan.strategy == "fsdp"
    assert "finalize_s" in report.timings
    assert_full_model_saved(save_dir, tiny_model_dir)
    # the intermediate full model is removed, the adapters are kept
    assert not (checkpoints_dir / "trained_model").exists()
    assert (checkpoints_dir / "adapter").exists() == lora


def test_failing_training_raises(tmp_path, tiny_model_dir, tiny_preference_dataset):
    import shutil

    from shinka.train.distributed import DistributedTrainingError

    # the tokenizer loads (the pairs are measured in this process), the weights don't (in the workers)
    broken_model = tmp_path / "broken_model"
    shutil.copytree(tiny_model_dir, broken_model)
    (broken_model / "model.safetensors").write_bytes(b"not weights")
    config = training_config(tmp_path, strategy="ddp")
    with pytest.raises(DistributedTrainingError, match="exited with code") as error:
        train(tmp_path, broken_model, tiny_preference_dataset, config, 2)
    # the cause, from the root cause section of torchrun's summary (see `shinka.train.worker`)
    message = str(error.value)
    assert "Root Cause" in message
    assert "safetensors" in message.lower() and "Error" in message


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


def long_pairs_dataset():
    """Pairs of generation 1 that fit in 64 tokens, of generation 2 whose
    prompt alone doesn't, and of generation 3 whose replies don't."""
    import datasets

    def pair(generation, prompt_words, reply_words, i):
        words = lambda count, offset: " ".join(f"w{(offset + j) % 60}" for j in range(count))
        return dict(
            generation=generation,
            prompt=[{"role": "user", "content": words(prompt_words, i)}],
            chosen=[{"role": "assistant", "content": words(reply_words, i + 1)}],
            rejected=[{"role": "assistant", "content": words(reply_words, i + 2)}],
        )

    rows = [pair(1, 5, 3, i) for i in range(4)] + [pair(2, 80, 3, i) for i in range(2)] + [pair(3, 30, 40, i) for i in range(2)]
    return datasets.Dataset.from_list(rows)


@pytest.mark.parametrize("strategy, processes", [("none", 0), ("ddp", 2)])
def test_cut_and_dropped_pairs_are_reported_without_drop_long_pairs(
    tmp_path, tiny_model_dir, strategy, processes, caplog
):
    config = training_config(tmp_path, strategy=strategy, precompute=False, drop_long_pairs=False)
    plan, report, _, _ = train(tmp_path, tiny_model_dir, long_pairs_dataset(), config, processes)
    pairs = report.pairs
    assert (pairs["pairs"], pairs["pairs_trained"], pairs["pairs_dropped"], pairs["pairs_truncated"]) == (8, 6, 2, 2)
    assert pairs["max_length"] == 64 and pairs["pairs_too_long"] == 4
    # the prompt of a generation 2 pair: 80 words, the template's markers and a 3-word reply
    assert pairs["longest_pair_tokens"] > 80
    assert (pairs["generations"], pairs["generations_trained"]) == ([1, 2, 3], [1, 3])
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any("2 of 8 preference pairs are not trained on" in w and "generation(s) [2]" in w for w in warnings)
    assert any("2 of 6 trained preference pairs have replies cut short" in w for w in warnings)
    assert any(f"at least {pairs['longest_pair_tokens']}" in w for w in warnings)


def test_warnings_without_pair_lengths(caplog):
    from shinka.train.distributed import warn_about_pairs

    warn_about_pairs({})
    warn_about_pairs({"pairs": 4, "pairs_trained": 4, "pairs_dropped": 0, "pairs_truncated": 0})
    assert not caplog.records
    warn_about_pairs({"pairs": 4, "pairs_trained": 3, "pairs_dropped": 1, "pairs_truncated": 0,
                      "max_length": 10, "longest_pair_tokens": None})
    message, = [record.getMessage() for record in caplog.records]
    assert "1 of 4 preference pairs are not trained on" in message and "at least" not in message


@pytest.mark.parametrize("strategy, processes", [("none", 0), ("ddp", 2)])
def test_long_pairs_are_dropped_before_training(tmp_path, tiny_model_dir, strategy, processes, caplog):
    config = training_config(tmp_path, strategy=strategy, precompute=False)
    plan, report, _, _ = train(tmp_path, tiny_model_dir, long_pairs_dataset(), config, processes)
    pairs = report.pairs
    # generation 2 (prompts too long) and 3 (replies too long) are dropped, nothing is cut short
    assert (pairs["pairs"], pairs["pairs_too_long"], pairs["pairs_trained"]) == (8, 4, 4)
    assert (pairs["pairs_dropped"], pairs["pairs_truncated"]) == (4, 0)
    assert (pairs["generations"], pairs["generations_trained"]) == ([1, 2, 3], [1])
    warnings = [record.getMessage() for record in caplog.records if record.levelname == "WARNING"]
    assert any(
        "4 of 8 preference pairs are dropped" in w and "generation(s) [2, 3]" in w and "at least" in w
        for w in warnings
    )
    assert not any("cut short" in w or "not trained on" in w for w in warnings)


def test_training_stops_when_every_pair_is_too_long(tmp_path, tiny_model_dir):
    import datasets

    from shinka.train.dataset import EmptyPreferenceDatasetError

    too_long = datasets.Dataset.from_list(long_pairs_dataset().to_list()[4:6])
    config = training_config(tmp_path, strategy="none", precompute=False)
    with pytest.raises(EmptyPreferenceDatasetError, match="none is left to train on"):
        train(tmp_path, tiny_model_dir, too_long, config, 0)
