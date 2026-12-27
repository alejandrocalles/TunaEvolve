"""Unit tests of the planning and launching of training with several GPUs
(no training: see test_dpo_training.py)."""
import json
import math
import pathlib
import sys

import pytest

from shinka.train import distributed
from shinka.train.configuration import (
    DPOHyperparameters,
    DistributedConfig,
    HardwareConfig,
    LoRAConfig,
)
from shinka.train.distributed import (
    BatchPlan,
    DistributedTrainingError,
    WorkerSpec,
    plan_batch_sizes,
    plan_training,
    run_worker,
    weights_size,
    worker_command,
    worker_env,
)

GIB = 2**30


# ==============================================================================
#       Configuration
# ==============================================================================

def test_distributed_config_defaults():
    config = DistributedConfig()
    assert (config.strategy, config.num_processes, config.keep_global_batch_size, config.fsdp_config) == (
        "auto", "auto", True, {}
    )


@pytest.mark.parametrize("kwargs", [
    {"strategy": "deepspeed"},
    {"num_processes": 0},
    {"num_processes": "all"},
    {"num_processes": True},
    {"fsdp_config": ["cpu_offload"]},
])
def test_distributed_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        DistributedConfig(**kwargs)


def test_distributed_config_parses_num_processes_and_plain_mappings():
    from omegaconf import OmegaConf

    config = DistributedConfig(
        num_processes="4",
        fsdp_config=OmegaConf.create({"cpu_offload": True, "transformer_layer_cls_to_wrap": ["A", "B"]}),
    )
    assert config.num_processes == 4
    assert type(config.fsdp_config) is dict
    assert type(config.fsdp_config["transformer_layer_cls_to_wrap"]) is list


def test_lora_target_modules_become_a_plain_list():
    from omegaconf import OmegaConf

    lora = LoRAConfig(target_modules=OmegaConf.create(["q_proj", "v_proj"]))
    assert type(lora.target_modules) is list
    json.dumps(lora.target_modules)


def test_hyperparameters_reject_empty_batches():
    with pytest.raises(ValueError):
        DPOHyperparameters(batch_size=0)


# ==============================================================================
#       Batch sizes
# ==============================================================================

@pytest.mark.parametrize("batch_size, accumulation, processes, expected", [
    # batch_size * accumulation = 8 pairs per update
    (4, 2, 1, BatchPlan(4, 2, 8)),
    (4, 2, 2, BatchPlan(4, 1, 8)),
    (4, 2, 4, BatchPlan(2, 1, 8)),
    (4, 2, 8, BatchPlan(1, 1, 8)),
    # 16 pairs per update
    (1, 16, 4, BatchPlan(1, 4, 16)),
    (2, 8, 4, BatchPlan(2, 2, 16)),
    (8, 2, 2, BatchPlan(8, 1, 16)),
    # 12 pairs on 8 processes: 2 pairs per process, 16 in all
    (4, 3, 8, BatchPlan(2, 1, 16, exact=False)),
    # 8 pairs on 3 processes: 3 pairs per process, 9 in all
    (4, 2, 3, BatchPlan(3, 1, 9, exact=False)),
    # more processes than pairs: one pair per process
    (2, 1, 4, BatchPlan(1, 1, 4, exact=False)),
])
def test_global_batch_size_is_kept(batch_size, accumulation, processes, expected):
    plan = plan_batch_sizes(batch_size, accumulation, processes, keep_global_batch_size=True)
    assert plan == expected
    assert plan.per_device_batch_size <= batch_size
    assert plan.global_batch_size == plan.per_device_batch_size * plan.gradient_accumulation_steps * processes


def test_global_batch_size_grows_with_processes_when_not_kept():
    assert plan_batch_sizes(4, 2, 4, keep_global_batch_size=False) == BatchPlan(4, 2, 32)


def test_batch_sizes_need_a_process():
    with pytest.raises(ValueError):
        plan_batch_sizes(4, 2, 0)


# ==============================================================================
#       Strategy
# ==============================================================================

def plan(strategy="auto", num_processes="auto", gpus=(80 * GIB,) * 4, lora=True, weights=24 * GIB, **kwargs):
    return plan_training(
        distributed_config=DistributedConfig(strategy=strategy, num_processes=num_processes, **kwargs),
        hyperparameters=DPOHyperparameters(batch_size=4, gradient_accumulation_steps=2),
        lora_enabled=lora,
        gpu_memory=list(gpus),
        model_weights_size=weights,
    )


@pytest.mark.parametrize("gpus", [(), (80 * GIB,)])
def test_auto_trains_in_this_process_with_at_most_one_gpu(gpus):
    result = plan(gpus=gpus)
    assert (result.strategy, result.num_processes) == ("none", 1)
    assert result.batch == BatchPlan(4, 2, 8)


def test_auto_uses_ddp_with_lora_when_the_model_fits():
    result = plan()
    assert (result.strategy, result.num_processes) == ("ddp", 4)
    assert result.batch == BatchPlan(2, 1, 8)


def test_auto_uses_fsdp_with_lora_when_the_weights_take_most_of_a_gpu():
    assert plan(gpus=(40 * GIB,) * 4, weights=24 * GIB).strategy == "fsdp"
    # the smallest GPU decides
    assert plan(gpus=(80 * GIB, 40 * GIB), weights=24 * GIB).strategy == "fsdp"


def test_auto_uses_ddp_when_sizes_are_unknown():
    assert plan(weights=None).strategy == "ddp"
    assert plan(gpus=(0, 0)).strategy == "ddp"


def test_auto_uses_fsdp_for_full_fine_tuning():
    assert plan(lora=False).strategy == "fsdp"


def test_auto_with_a_single_process_trains_in_this_process():
    assert plan(num_processes=1).strategy == "none"


@pytest.mark.parametrize("strategy", ["auto", "ddp", "fsdp"])
@pytest.mark.parametrize("gpus", [(), (80 * GIB,), (80 * GIB,) * 4])
def test_more_processes_than_gpus_are_refused(strategy, gpus):
    with pytest.raises(ValueError, match=f"only {len(gpus)} GPU"):
        plan(strategy=strategy, num_processes=8, gpus=gpus)


def test_strategy_none_ignores_num_processes():
    assert plan(strategy="none", num_processes=8, gpus=(80 * GIB,)).num_processes == 1


def test_explicit_strategies_are_used():
    assert plan(strategy="none").strategy == "none"
    assert plan(strategy="ddp", lora=False).strategy == "ddp"
    result = plan(strategy="fsdp", num_processes=2)
    assert (result.strategy, result.num_processes, result.reason) == ("fsdp", 2, "configured")
    # a single process is allowed, e.g. FSDP with CPU offloading on one GPU
    assert plan(strategy="fsdp", gpus=(80 * GIB,)).num_processes == 1


def test_distributed_strategies_need_gpus():
    with pytest.raises(ValueError, match="none is visible"):
        plan(strategy="ddp", gpus=())


def test_keep_global_batch_size_is_passed_on():
    assert plan(strategy="ddp", keep_global_batch_size=False).batch == BatchPlan(4, 2, 32)


def test_plan_description_names_the_strategy_and_batches():
    description = plan().describe()
    assert "strategy=ddp" in description and "pairs per update=8" in description


def write_safetensors_header(path, tensors):
    """Writes a safetensors file with only a header, declaring tensors of the
    given dtypes and shapes: enough for `weights_size`, which reads no weights."""
    import struct

    header, offset = {"__metadata__": {"format": "pt"}}, 0
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * distributed.SAFETENSORS_DTYPE_SIZES[dtype]
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + size]}
        offset += size
    data = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(data)) + data)


def test_weights_size_counts_the_elements_of_real_safetensors_files(tmp_path):
    import torch
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(100, 10, dtype=torch.bfloat16)}, str(tmp_path / "model-00001.safetensors"))
    save_file({"b": torch.zeros(500, dtype=torch.float32)}, str(tmp_path / "model-00002.safetensors"))
    (tmp_path / "config.json").write_text("{}")
    assert weights_size(tmp_path) == 1000 * 2 + 500 * 4
    assert weights_size(tmp_path, dtype="bfloat16") == 1500 * 2
    assert weights_size(tmp_path, dtype="float32") == 1500 * 4


def test_weights_size_without_weights(tmp_path):
    assert weights_size(tmp_path / "missing") is None
    assert weights_size(tmp_path) is None


def test_weights_size_falls_back_to_the_file_sizes(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"x" * 10)
    assert weights_size(tmp_path, dtype="float32") == 10
    (tmp_path / "model.safetensors").write_bytes(b"not a safetensors file")
    assert weights_size(tmp_path, dtype="float32") == len(b"not a safetensors file")


def test_auto_counts_the_dtype_the_weights_are_loaded_in(tmp_path):
    from shinka.train.configuration import weights_dtype

    # a 22.7 GiB bf16 checkpoint, trained with LoRA on 48 GiB GPUs
    elements = int(22.7 * GIB / 2)
    write_safetensors_header(tmp_path / "model.safetensors", {"weight": ("BF16", (elements,))})
    lora = LoRAConfig(enabled=True)
    for precision, expected in [({"bf16": True, "fp16": False}, "ddp"), ({"bf16": False, "fp16": False}, "fsdp")]:
        dtype = weights_dtype(HardwareConfig(**precision), lora)
        result = plan(gpus=(48 * GIB,) * 4, lora=True, weights=weights_size(tmp_path, dtype=dtype))
        assert result.strategy == expected, (precision, result.describe())


@pytest.mark.parametrize("bf16, fp16, lora, expected", [
    (True, False, True, "bfloat16"),
    (True, False, False, "bfloat16"),
    (False, True, True, "float16"),
    (False, True, False, "float32"),
    (False, False, True, "float32"),
])
def test_weights_dtype(bf16, fp16, lora, expected):
    from shinka.train.configuration import weights_dtype

    assert weights_dtype(HardwareConfig(bf16=bf16, fp16=fp16), LoRAConfig(enabled=lora)) == expected


def test_visible_gpu_memory_without_gpus(monkeypatch):
    import torch

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    assert distributed.visible_gpu_memory() == []


def test_visible_gpu_memory_honours_cuda_visible_devices(monkeypatch):
    import types
    import torch

    memory = [10, 20, 30, 40]
    fake_nvml = types.SimpleNamespace(
        nvmlInit=lambda: None,
        nvmlShutdown=lambda: None,
        nvmlDeviceGetCount=lambda: len(memory),
        nvmlDeviceGetHandleByIndex=lambda index: index,
        nvmlDeviceGetMemoryInfo=lambda handle: types.SimpleNamespace(total=memory[handle]),
    )
    monkeypatch.setitem(sys.modules, "pynvml", fake_nvml)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "3,1")
    assert distributed.visible_gpu_memory() == [40, 20]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa,GPU-bbbb")
    assert distributed.visible_gpu_memory() == [10, 10]


# ==============================================================================
#       Worker
# ==============================================================================

def make_spec(tmp_path, **kwargs):
    defaults = dict(
        dataset_dir=str(tmp_path / "dataset"),
        model_dir=str(tmp_path / "model"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        save_dir=str(tmp_path / "checkpoints" / "latest"),
        hyperparameters=DPOHyperparameters(batch_size=2, precompute_ref_log_probs=True),
        hardware=HardwareConfig(bf16=True, fp16=False, attn_implementation="sdpa"),
        lora=LoRAConfig(enabled=True, target_modules=["q_proj"]),
        logging_steps=1,
        strategy="fsdp",
        per_device_batch_size=1,
        gradient_accumulation_steps=2,
        fsdp_config={"cpu_offload": True},
    )
    defaults.update(kwargs)
    return WorkerSpec(**defaults)


def test_worker_spec_round_trip(tmp_path):
    spec = make_spec(tmp_path)
    path = tmp_path / "inputs" / "spec.json"
    spec.save(path)
    assert WorkerSpec.load(path) == spec


def test_worker_command_runs_one_process_per_gpu_on_a_free_port(tmp_path):
    command = worker_command(tmp_path / "spec.json", 4)
    assert command[:3] == [sys.executable, "-m", "torch.distributed.run"]
    assert "--standalone" in command and "--nproc-per-node=4" in command
    assert command[-3:] == ["-m", "shinka.train.worker", str(tmp_path / "spec.json")]


def test_worker_env_makes_the_package_importable(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/somewhere")
    env = worker_env()
    first, rest = env["PYTHONPATH"].split(":", 1)
    assert (pathlib.Path(first) / "shinka" / "train" / "worker.py").exists()
    assert rest == "/somewhere"
    assert env["PYTHONUNBUFFERED"] == "1"


def test_run_worker_writes_the_output_to_the_log(tmp_path, capsys):
    log = tmp_path / "logs" / "worker.log"
    run_worker([sys.executable, "-c", "print('line 1'); import sys; print('line 2', file=sys.stderr)"], log_path=log)
    assert log.read_text().splitlines() == ["line 1", "line 2"]
    assert "line 1" in capsys.readouterr().out


def test_run_worker_reports_failures_with_the_last_lines(tmp_path):
    log = tmp_path / "worker.log"
    script = "for i in range(100): print(f'line {i}')\nraise SystemExit(3)"
    with pytest.raises(DistributedTrainingError, match="code 3") as error:
        run_worker([sys.executable, "-c", script], log_path=log, echo=False)
    assert "line 99" in str(error.value) and "line 10\n" not in str(error.value)
    assert len(log.read_text().splitlines()) == 100


TORCHRUN_SUMMARY = [
    "[rank0]: Traceback (most recent call last):\n",
    "[rank0]: OSError: no model here\n",
    "Traceback (most recent call last):\n",
    *[f"  torchrun frame {i}\n" for i in range(30)],
    "torch.distributed.elastic.multiprocessing.errors.ChildFailedError:\n",
    "============================================================\n",
    "shinka.train.worker FAILED\n",
    "Failures:\n",
    "[1]:\n",
    "  rank      : 1 (local_rank: 1)\n",
    "  traceback : Traceback (most recent call last):\n",
    "  OSError: no model here\n",
    "------------------------------------------------------------\n",
    "Root Cause (first observed failure):\n",
    "[0]:\n",
    "  rank      : 0 (local_rank: 0)\n",
    "  traceback : Traceback (most recent call last):\n",
    "    File \"dpo.py\", line 1, in train_dpo_distributed\n",
    "  OSError: no model here\n",
    "============================================================\n",
]


def test_failure_excerpt_quotes_the_root_cause():
    from shinka.train.distributed import failure_excerpt

    excerpt = failure_excerpt(TORCHRUN_SUMMARY)
    assert excerpt.startswith("Root Cause (first observed failure):")
    assert "rank      : 0" in excerpt and "OSError: no model here" in excerpt
    assert "torchrun frame" not in excerpt


def test_failure_excerpt_shortens_long_tracebacks():
    from shinka.train.distributed import FAILURE_EXCERPT_LINES, failure_excerpt

    frames = [f"    frame {i}\n" for i in range(500)]
    lines = ["Root Cause (first observed failure):\n", "  rank      : 0\n", *frames, "  OSError: no model here\n"]
    excerpt = failure_excerpt(lines).splitlines()
    assert len(excerpt) == FAILURE_EXCERPT_LINES + 1
    assert excerpt[0].startswith("Root Cause") and excerpt[1] == "  rank      : 0"
    assert excerpt[-1] == "  OSError: no model here"
    assert any("lines ...]" in line for line in excerpt)


def test_failure_excerpt_without_a_summary_quotes_the_last_lines():
    from shinka.train.distributed import FAILURE_TAIL_LINES, failure_excerpt

    lines = [f"line {i}\n" for i in range(100)]
    assert failure_excerpt(lines) == "".join(lines[-FAILURE_TAIL_LINES:])


def test_run_dpo_training_starts_the_worker_with_the_plan(tmp_path, monkeypatch, tiny_preference_dataset):
    from shinka.train.configuration import DPOTrainingConfig

    commands = []

    def fake_run_worker(command, log_path, env=None, echo=True):
        commands.append((command, log_path))
        spec = WorkerSpec.load(command[-1])
        pathlib.Path(spec.report_path).write_text(json.dumps({"timings": {"train_s": 1.0}, "pairs": {"pairs": 8}}))

    monkeypatch.setattr(distributed, "run_worker", fake_run_worker)
    monkeypatch.setattr("shinka.train.dpo.measure_pairs", lambda dataset, model_dir: None)
    config = DPOTrainingConfig(
        model_id="model",
        base_output_dir=str(tmp_path),
        hyperparameters=DPOHyperparameters(batch_size=4, gradient_accumulation_steps=2),
        lora=LoRAConfig(enabled=True),
        distributed=DistributedConfig(strategy="auto", fsdp_config={"cpu_offload": True}),
    )
    checkpoints = tmp_path / "checkpoints_for_period_1"
    plan, report = distributed.run_dpo_training(
        dataset=tiny_preference_dataset,
        model_dir=str(tmp_path / "model"),
        checkpoints_dir=str(checkpoints),
        save_dir=str(checkpoints / "latest"),
        training_config=config,
        gpu_memory=[80 * GIB] * 2,
    )
    assert (plan.strategy, plan.num_processes) == ("ddp", 2)
    (command, log_path), = commands
    assert "--nproc-per-node=2" in command
    assert log_path == checkpoints / distributed.LOG_FILE
    spec = WorkerSpec.load(command[-1])
    assert (spec.strategy, spec.per_device_batch_size, spec.gradient_accumulation_steps) == ("ddp", 4, 1)
    assert spec.fsdp_config == {"cpu_offload": True}
    import datasets

    assert len(datasets.load_from_disk(spec.dataset_dir)) == len(tiny_preference_dataset)
    assert report.timings["train_s"] == 1.0 and report.timings["total_s"] >= 0
    # what the main process knows (lengths unknown here), with what the workers report
    assert report.pairs["pairs"] == 8 and report.pairs["pairs_too_long"] is None


# ==============================================================================
#       Trainer arguments
# ==============================================================================

def training_args(tmp_path, strategy="none", lora=True, hardware=None, fsdp_config=None, **hyperparameters):
    from shinka.train.dpo import build_training_args

    return build_training_args(
        checkpoints_dir=str(tmp_path),
        hyperparameters=DPOHyperparameters(**hyperparameters),
        hardware_config=hardware or HardwareConfig(fp16=False, bf16=False),
        lora_config=LoRAConfig(enabled=lora),
        logging_steps=1,
        strategy=strategy,
        fsdp_config=fsdp_config,
        use_cpu=True,
    )


def test_use_cpu_reaches_training_in_this_process(tmp_path, monkeypatch, tiny_preference_dataset):
    from shinka.train import dpo
    from shinka.train.configuration import DPOTrainingConfig

    calls = []
    monkeypatch.setattr(dpo, "launch_dpo", lambda **kwargs: calls.append(kwargs) or {"timings": {}, "pairs": {}})
    monkeypatch.setattr(dpo, "measure_pairs", lambda dataset, model_dir: None)
    config = DPOTrainingConfig(model_id="model", base_output_dir=str(tmp_path))
    plan, _ = distributed.run_dpo_training(
        dataset=tiny_preference_dataset,
        model_dir=str(tmp_path / "model"),
        checkpoints_dir=str(tmp_path / "checkpoints"),
        save_dir=str(tmp_path / "checkpoints" / "latest"),
        training_config=config,
        gpu_memory=[80 * GIB],
        use_cpu=True,
    )
    assert plan.strategy == "none"
    assert calls[0]["use_cpu"] is True


def test_training_args_in_a_single_process(tmp_path):
    args = training_args(tmp_path, batch_size=3, gradient_accumulation_steps=5, precompute_ref_log_probs=True)
    assert (args.per_device_train_batch_size, args.gradient_accumulation_steps) == (3, 5)
    assert args.precompute_ref_log_probs
    assert not args.fsdp
    assert args.save_only_model and args.save_strategy == "epoch"
    assert args.model_init_kwargs == {"dtype": "float32"}


def test_training_args_pass_the_model_options(tmp_path):
    hardware = HardwareConfig(fp16=False, bf16=True, attn_implementation="sdpa")
    args = training_args(tmp_path, hardware=hardware)
    assert args.model_init_kwargs == {"dtype": "bfloat16", "attn_implementation": "sdpa"}


def test_training_args_without_epoch_checkpoints(tmp_path):
    from shinka.train.dpo import build_training_args

    args = build_training_args(
        checkpoints_dir=str(tmp_path),
        hyperparameters=DPOHyperparameters(),
        hardware_config=HardwareConfig(fp16=False, bf16=False),
        lora_config=LoRAConfig(),
        logging_steps=1,
        save_epoch_checkpoints=False,
        use_cpu=True,
    )
    assert args.save_strategy == "no"


def test_training_args_with_fsdp(tmp_path):
    hardware = HardwareConfig(fp16=False, bf16=False, gradient_checkpointing=True)
    args = training_args(tmp_path, strategy="fsdp", lora=False, hardware=hardware, fsdp_config={"cpu_offload": True})
    assert args.fsdp
    assert args.fsdp_config["version"] == 2
    assert args.fsdp_config["cpu_offload"]
    # FSDP's activation checkpointing replaces gradient checkpointing
    assert args.fsdp_config["activation_checkpointing"]
    assert not args.gradient_checkpointing
    assert args.fsdp_plugin_args["state_dict_type"] == "FULL_STATE_DICT"


def test_fsdp_options_take_precedence(tmp_path):
    hardware = HardwareConfig(fp16=False, bf16=False, gradient_checkpointing=True)
    args = training_args(
        tmp_path, strategy="fsdp", hardware=hardware, fsdp_config={"activation_checkpointing": False}
    )
    assert not args.fsdp_config["activation_checkpointing"]
    assert args.gradient_checkpointing


def test_precompute_is_turned_off_with_fsdp_and_lora(tmp_path, caplog):
    assert not training_args(tmp_path, strategy="fsdp", lora=True, precompute_ref_log_probs=True).precompute_ref_log_probs
    assert "not supported with FSDP and LoRA" in caplog.text
    assert training_args(tmp_path, strategy="fsdp", lora=False, precompute_ref_log_probs=True).precompute_ref_log_probs
    assert training_args(tmp_path, strategy="ddp", lora=True, precompute_ref_log_probs=True).precompute_ref_log_probs


def test_worker_env_shares_the_cpus(monkeypatch):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.setattr(distributed, "_num_cpus", lambda: 16)
    assert worker_env(4)["OMP_NUM_THREADS"] == "4"
    assert worker_env(32)["OMP_NUM_THREADS"] == "1"
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert worker_env(4)["OMP_NUM_THREADS"] == "2"



# ==============================================================================
#       FSDP options that make training silently wrong
# ==============================================================================

@pytest.mark.parametrize("fsdp_config", [
    {"cpu_ram_efficient_loading": True},
    {"cpu_ram_efficient_loading": "true"},
    {"cpu_ram_efficient_loading": "1"},
    {"fsdp_cpu_ram_efficient_loading": "yes"},
])
def test_cpu_ram_efficient_loading_is_refused_without_lora(tmp_path, fsdp_config):
    from shinka.train.configuration import DPOTrainingConfig

    with pytest.raises(ValueError, match="cpu_ram_efficient_loading is not supported without LoRA"):
        DPOTrainingConfig(
            model_id="model",
            base_output_dir=str(tmp_path),
            lora=LoRAConfig(enabled=False),
            distributed=DistributedConfig(fsdp_config=fsdp_config),
        )
    with pytest.raises(ValueError, match="not supported without LoRA"):
        training_args(tmp_path, strategy="fsdp", lora=False, fsdp_config=fsdp_config)


@pytest.mark.parametrize("lora, fsdp_config", [
    (True, {"cpu_ram_efficient_loading": True}),
    (False, {"cpu_ram_efficient_loading": False}),
    (False, {"cpu_ram_efficient_loading": "false"}),
    (False, {"cpu_offload": True}),
])
def test_other_fsdp_options_are_accepted(tmp_path, lora, fsdp_config):
    from shinka.train.configuration import DPOTrainingConfig

    DPOTrainingConfig(
        model_id="model",
        base_output_dir=str(tmp_path),
        lora=LoRAConfig(enabled=lora),
        distributed=DistributedConfig(fsdp_config=fsdp_config),
    )
    training_args(tmp_path, strategy="fsdp", lora=lora, fsdp_config=fsdp_config)


def test_fsdp_flags_must_be_booleans():
    from shinka.train.configuration import check_fsdp_config

    with pytest.raises(ValueError, match="must be a boolean"):
        check_fsdp_config({"cpu_ram_efficient_loading": "maybe"}, lora_enabled=False)


def test_cpu_ram_efficient_loading_is_refused_from_hydra():
    import hydra
    from hydra import compose, initialize_config_dir

    configs = pathlib.Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = compose(config_name="tuna_config", overrides=[
            "training_config.lora.enabled=false",
            "+training_config.distributed.fsdp_config.cpu_ram_efficient_loading=true",
        ])
    with pytest.raises(Exception, match="not supported without LoRA"):
        hydra.utils.instantiate(cfg.training_config)
