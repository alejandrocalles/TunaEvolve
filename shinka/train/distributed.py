"""Training with several GPUs: one process per GPU, launched by `torchrun`.

The launcher runs in a single process that holds the evolution loop, the
database and the vLLM server, so it can't become one of the training
processes: each training period with DDP or FSDP runs `shinka.train.worker`
in a subprocess instead, from a specification (`WorkerSpec`) and a
preference dataset saved in the checkpoints folder of the period. The GPU
memory of training is released when the subprocess exits, before the next
vLLM server starts.
"""
import collections
import dataclasses
import json
import logging
import math
import os
import pathlib
import subprocess
import sys
import time
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union

import datasets

from .configuration import (
    DPOHyperparameters,
    DPOTrainingConfig,
    DistributedConfig,
    HardwareConfig,
    LoRAConfig,
)

logger = logging.getLogger(__name__)

# with LoRA, "auto" chooses DDP if the weights take at most this fraction of the memory of a GPU
DDP_MAX_WEIGHTS_FRACTION = 0.5

# the files of a distributed training period, in its checkpoints folder
INPUTS_DIR = "dpo_inputs"
SPEC_FILE = "spec.json"
DATASET_DIR = "dataset"
TIMINGS_FILE = "timings.json"
LOG_FILE = "dpo_worker.log"

# the number of lines of the worker's output shown when it fails
FAILURE_TAIL_LINES = 40


class DistributedTrainingError(RuntimeError):
    """Raised when the training processes fail."""


# ==============================================================================
#       Planning
# ==============================================================================

@dataclasses.dataclass(frozen=True)
class BatchPlan:
    """The batch sizes of a training period.

    Attributes:
        per_device_batch_size: Preference pairs per process and step.
        gradient_accumulation_steps: Steps per update.
        global_batch_size: Preference pairs per update, over all processes.
        exact: Whether the global batch size is the one that was asked for.
    """
    per_device_batch_size: int
    gradient_accumulation_steps: int
    global_batch_size: int
    exact: bool = True


def plan_batch_sizes(
    batch_size: int,
    gradient_accumulation_steps: int,
    num_processes: int,
    keep_global_batch_size: bool = True,
) -> BatchPlan:
    """The batch sizes of each process.

    With `keep_global_batch_size`, each process trains on
    `batch_size * gradient_accumulation_steps / num_processes` pairs per
    update (rounded up if `num_processes` doesn't divide it), split into the
    largest batches of at most `batch_size` pairs that divide it, so that an
    update uses as many pairs as with a single process. Otherwise each
    process uses `batch_size` and `gradient_accumulation_steps` as they are.
    """
    if num_processes < 1:
        raise ValueError(f"num_processes must be at least 1, got {num_processes}")
    if not keep_global_batch_size or num_processes == 1:
        return BatchPlan(
            per_device_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            global_batch_size=batch_size * gradient_accumulation_steps * num_processes,
        )
    target = batch_size * gradient_accumulation_steps
    per_process = math.ceil(target / num_processes)
    per_device = max(size for size in range(1, min(batch_size, per_process) + 1) if per_process % size == 0)
    return BatchPlan(
        per_device_batch_size=per_device,
        gradient_accumulation_steps=per_process // per_device,
        global_batch_size=per_process * num_processes,
        exact=per_process * num_processes == target,
    )


@dataclasses.dataclass(frozen=True)
class TrainingPlan:
    """How a training period runs.

    Attributes:
        strategy: "none" (a single process), "ddp" or "fsdp".
        num_processes: The number of training processes.
        batch: The batch sizes of each process.
        reason: Why this strategy was chosen.
    """
    strategy: Literal["none", "ddp", "fsdp"]
    num_processes: int
    batch: BatchPlan
    reason: str

    def describe(self) -> str:
        batch = self.batch
        return (
            f"strategy={self.strategy} ({self.reason}), processes={self.num_processes}, "
            f"pairs per process and step={batch.per_device_batch_size}, "
            f"accumulation steps={batch.gradient_accumulation_steps}, "
            f"pairs per update={batch.global_batch_size}"
        )


def weights_size(model_dir: Union[str, pathlib.Path]) -> Optional[int]:
    """The size in bytes of the weights of a local model (its safetensors
    files), or `None` if unknown."""
    directory = pathlib.Path(model_dir)
    if not directory.is_dir():
        return None
    files = list(directory.glob("*.safetensors")) or list(directory.glob("*.bin"))
    return sum(path.stat().st_size for path in files) or None


def visible_gpu_memory() -> List[int]:
    """The total memory in bytes of each GPU visible to this process.

    Uses NVML, which, unlike PyTorch's CUDA calls, doesn't create a CUDA
    context in this process: the context would take GPU memory from the
    training processes for as long as the launcher runs.
    """
    import torch

    count = torch.cuda.device_count()  # honours CUDA_VISIBLE_DEVICES without initializing CUDA
    if count == 0:
        return []
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            memory = [
                pynvml.nvmlDeviceGetMemoryInfo(pynvml.nvmlDeviceGetHandleByIndex(index)).total
                for index in range(pynvml.nvmlDeviceGetCount())
            ]
        finally:
            pynvml.nvmlShutdown()
    except Exception as error:  # NVML missing or failing: sizes unknown
        logger.warning(f"Could not read the memory of the GPUs with NVML: {error}")
        return [0] * count
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        indices = [item.strip() for item in visible.split(",") if item.strip()]
        if all(index.isdigit() and int(index) < len(memory) for index in indices):
            memory = [memory[int(index)] for index in indices]
        else:
            # GPU UUIDs or MIG devices: assume the smallest GPU
            memory = [min(memory)] * count if memory else []
    return memory[:count]


def plan_training(
    distributed_config: DistributedConfig,
    hyperparameters: DPOHyperparameters,
    lora_enabled: bool,
    gpu_memory: Sequence[int],
    model_weights_size: Optional[int] = None,
) -> TrainingPlan:
    """Chooses how a training period runs.

    Args:
        gpu_memory:
            The total memory in bytes of each visible GPU (0 if unknown), see
            `visible_gpu_memory`.
        model_weights_size:
            The size in bytes of the weights of the model, see `weights_size`.

    Raises:
        ValueError: The configuration asks for more GPUs than are visible.
    """
    num_gpus = len(gpu_memory)
    strategy = distributed_config.strategy
    requested = distributed_config.num_processes

    if strategy == "auto":
        available = num_gpus if requested == "auto" else min(requested, num_gpus)
        if available <= 1:
            strategy, reason = "none", f"auto: {num_gpus} GPU(s) visible"
        elif not lora_enabled:
            strategy, reason = "fsdp", "auto: full fine-tuning on several GPUs"
        else:
            smallest = min(gpu_memory[:available])
            if model_weights_size is not None and smallest > 0 and model_weights_size > DDP_MAX_WEIGHTS_FRACTION * smallest:
                strategy, reason = "fsdp", (
                    f"auto: LoRA, but the weights ({model_weights_size / 2**30:.1f} GiB) take more than "
                    f"{DDP_MAX_WEIGHTS_FRACTION:.0%} of a GPU ({smallest / 2**30:.0f} GiB)"
                )
            else:
                strategy, reason = "ddp", "auto: LoRA on several GPUs"
    else:
        reason = "configured"

    if strategy == "none":
        batch = plan_batch_sizes(hyperparameters.batch_size, hyperparameters.gradient_accumulation_steps, 1)
        return TrainingPlan(strategy="none", num_processes=1, batch=batch, reason=reason)

    if num_gpus == 0:
        raise ValueError(f"The {strategy} training strategy needs GPUs, but none is visible")
    num_processes = num_gpus if requested == "auto" else requested
    if num_processes > num_gpus:
        raise ValueError(
            f"num_processes was {num_processes}, but only {num_gpus} GPU(s) are visible"
        )
    batch = plan_batch_sizes(
        hyperparameters.batch_size,
        hyperparameters.gradient_accumulation_steps,
        num_processes,
        keep_global_batch_size=distributed_config.keep_global_batch_size,
    )
    return TrainingPlan(strategy=strategy, num_processes=num_processes, batch=batch, reason=reason)


# ==============================================================================
#       Worker specification
# ==============================================================================

@dataclasses.dataclass
class WorkerSpec:
    """Everything a training process needs, saved as JSON for `shinka.train.worker`."""
    dataset_dir: str
    model_dir: str
    checkpoints_dir: str
    save_dir: str
    hyperparameters: DPOHyperparameters
    hardware: HardwareConfig
    lora: LoRAConfig
    logging_steps: int
    strategy: Literal["ddp", "fsdp"]
    per_device_batch_size: int
    gradient_accumulation_steps: int
    fsdp_config: Dict[str, Any] = dataclasses.field(default_factory=dict)
    save_epoch_checkpoints: bool = True
    timings_path: Optional[str] = None
    use_cpu: bool = False

    def to_json(self) -> str:
        return json.dumps(dataclasses.asdict(self), indent=2)

    @classmethod
    def from_json(cls, text: str) -> "WorkerSpec":
        data = json.loads(text)
        data["hyperparameters"] = DPOHyperparameters(**data["hyperparameters"])
        data["hardware"] = HardwareConfig(**data["hardware"])
        data["lora"] = LoRAConfig(**data["lora"])
        return cls(**data)

    def save(self, path: pathlib.Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json())

    @classmethod
    def load(cls, path: Union[str, pathlib.Path]) -> "WorkerSpec":
        return cls.from_json(pathlib.Path(path).read_text())


# ==============================================================================
#       Running the worker
# ==============================================================================

def worker_command(spec_path: Union[str, pathlib.Path], num_processes: int) -> List[str]:
    """The command that runs `num_processes` training processes on this machine.

    `--standalone` makes `torchrun` pick a free port for the processes to
    meet at, so that it can't collide with another run or a vLLM server.
    """
    return [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone",
        "--nnodes=1",
        f"--nproc-per-node={num_processes}",
        "-m", "shinka.train.worker",
        str(spec_path),
    ]


def _num_cpus() -> int:
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def worker_env(num_processes: int = 1) -> Dict[str, str]:
    """The environment of the training processes: this one, with the
    folder of the `shinka` package importable and unbuffered output."""
    env = dict(os.environ)
    package_root = str(pathlib.Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [package_root, env.get("PYTHONPATH")]))
    env["PYTHONUNBUFFERED"] = "1"
    # the tokenizers would warn about forking in every process
    env.setdefault("TOKENIZERS_PARALLELISM", "false")
    # `torchrun` sets 1 thread per process otherwise; share the CPUs instead
    env.setdefault("OMP_NUM_THREADS", str(max(1, _num_cpus() // max(1, num_processes))))
    return env


def run_worker(
    command: Sequence[str],
    log_path: pathlib.Path,
    env: Optional[Dict[str, str]] = None,
    echo: bool = True,
) -> None:
    """Runs the training processes, writing their output to `log_path` and,
    with `echo`, to the standard output of this process.

    The processes are killed if this process is interrupted.

    Raises:
        DistributedTrainingError: The command exited with an error.
    """
    from shinka.vllm import kill_process_tree

    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info(f"Starting the training processes: '{' '.join(command)}' (log: {log_path})")
    tail: collections.deque = collections.deque(maxlen=FAILURE_TAIL_LINES)
    with open(log_path, "w", buffering=1) as log_file:
        process = subprocess.Popen(
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            bufsize=1,
            env=env if env is not None else worker_env(),
        )
        try:
            assert process.stdout is not None
            for line in process.stdout:
                log_file.write(line)
                tail.append(line)
                if echo:
                    sys.stdout.write(line)
                    sys.stdout.flush()
            return_code = process.wait()
        except BaseException:
            logger.error("Interrupted: stopping the training processes")
            kill_process_tree(pid=process.pid, include_parent=True, timeout=30)
            raise
    if return_code != 0:
        raise DistributedTrainingError(
            f"The training processes exited with code {return_code}. Last lines of {log_path}:\n"
            + "".join(tail)
        )


def run_dpo_training(
    dataset: datasets.Dataset,
    model_dir: str,
    checkpoints_dir: str,
    save_dir: str,
    training_config: DPOTrainingConfig,
    gpu_memory: Optional[Sequence[int]] = None,
    use_cpu: bool = False,
) -> Tuple[TrainingPlan, Dict[str, float]]:
    """Trains a model with DPO for one training period, in this process or
    with one process per GPU depending on `training_config.distributed`.

    The trained model is saved as a full model to `save_dir`, see `launch_dpo`.

    Args:
        gpu_memory:
            The memory of each visible GPU in bytes; read with NVML if unset.
        use_cpu:
            Train on the CPU (with `gloo` with several processes), for tests:
            `gpu_memory` then only gives the number of processes.

    Returns:
        The plan of the period, and the duration of each phase of training
        in seconds.
    """
    from .dpo import launch_dpo

    if gpu_memory is None:
        gpu_memory = visible_gpu_memory()
    plan = plan_training(
        distributed_config=training_config.distributed,
        hyperparameters=training_config.hyperparameters,
        lora_enabled=training_config.lora.enabled,
        gpu_memory=gpu_memory,
        model_weights_size=weights_size(model_dir),
    )
    logger.info(f"Training plan: {plan.describe()}")
    if not plan.batch.exact:
        configured = training_config.hyperparameters
        logger.warning(
            f"{plan.num_processes} processes can't split the global batch of "
            f"{configured.batch_size * configured.gradient_accumulation_steps} pairs "
            f"(batch_size * gradient_accumulation_steps) evenly: using "
            f"{plan.batch.global_batch_size} pairs per update instead"
        )

    if plan.strategy == "none":
        timings = launch_dpo(
            dataset=dataset,
            model_dir=model_dir,
            checkpoints_dir=checkpoints_dir,
            save_dir=save_dir,
            hyperparameters=training_config.hyperparameters,
            hardware_config=training_config.hardware,
            lora_config=training_config.lora,
            logging_steps=training_config.logging_steps,
            save_epoch_checkpoints=training_config.save_epoch_checkpoints,
        )
        return plan, timings

    start = time.perf_counter()
    inputs_dir = pathlib.Path(checkpoints_dir) / INPUTS_DIR
    dataset_dir = inputs_dir / DATASET_DIR
    # the processes load the dataset from disk: they share its cache files,
    # e.g. those of the precomputed reference log-probs
    dataset.save_to_disk(str(dataset_dir))
    spec = WorkerSpec(
        dataset_dir=str(dataset_dir),
        model_dir=str(model_dir),
        checkpoints_dir=str(checkpoints_dir),
        save_dir=str(save_dir),
        hyperparameters=training_config.hyperparameters,
        hardware=training_config.hardware,
        lora=training_config.lora,
        logging_steps=training_config.logging_steps,
        strategy=plan.strategy,
        per_device_batch_size=plan.batch.per_device_batch_size,
        gradient_accumulation_steps=plan.batch.gradient_accumulation_steps,
        fsdp_config=training_config.distributed.fsdp_config,
        save_epoch_checkpoints=training_config.save_epoch_checkpoints,
        timings_path=str(inputs_dir / TIMINGS_FILE),
        use_cpu=use_cpu,
    )
    spec_path = inputs_dir / SPEC_FILE
    spec.save(spec_path)

    run_worker(
        worker_command(spec_path, plan.num_processes),
        log_path=pathlib.Path(checkpoints_dir) / LOG_FILE,
        env=worker_env(plan.num_processes),
    )
    total = time.perf_counter() - start

    timings: Dict[str, float] = {}
    timings_path = pathlib.Path(spec.timings_path)
    if timings_path.exists():
        timings.update(json.loads(timings_path.read_text()))
    # includes starting the processes and importing the libraries
    timings["total_s"] = total
    return plan, timings
