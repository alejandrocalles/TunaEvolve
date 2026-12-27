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
import struct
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
    weights_dtype,
)

logger = logging.getLogger(__name__)

# with LoRA, "auto" chooses DDP if the weights take at most this fraction of the memory of a GPU
DDP_MAX_WEIGHTS_FRACTION = 0.5

# the inputs of the training processes, in the checkpoints folder of a period
INPUTS_DIR = "dpo_inputs"
SPEC_FILE = "spec.json"
DATASET_DIR = "dataset"
# what the main process reports back (`TrainingReport`)
REPORT_FILE = "report.json"
# the records of a training period, in its logs folder (by default, its checkpoints folder):
# the output of the training processes
LOG_FILE = "dpo_worker.log"
# the preference dataset, one pair per line
PREFERENCE_PAIRS_FILE = "preference_pairs.jsonl"
# and a copy of `SPEC_FILE`, besides the files of `shinka.train.dpo`

# the lines of the worker's output kept to explain a failure
FAILURE_BUFFER_LINES = 1000
# the most lines of the worker's output an exception quotes
FAILURE_EXCERPT_LINES = 80
# the lines of the output quoted when `torchrun`'s summary names no root cause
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


# bytes per element of the dtypes weights are loaded in for training
DTYPE_SIZES = {"bfloat16": 2, "float16": 2, "float32": 4}

# bytes per element of the dtypes of safetensors files
SAFETENSORS_DTYPE_SIZES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
    "U32": 4, "I32": 4, "F32": 4,
    "U64": 8, "I64": 8, "F64": 8,
}


def safetensors_tensors(path: pathlib.Path) -> List[Tuple[str, int]]:
    """The dtype and number of elements of each tensor of a safetensors file,
    read from its header (the first few kilobytes) without loading the weights.

    Raises:
        ValueError: The file is not a valid safetensors file.
    """
    with open(path, "rb") as file:
        prefix = file.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path} is too short to be a safetensors file")
        header_size, = struct.unpack("<Q", prefix)
        if header_size > 100 * 2**20:
            raise ValueError(f"{path} has an implausible safetensors header size ({header_size} bytes)")
        try:
            header = json.loads(file.read(header_size))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path} has no valid safetensors header: {error}") from error
    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        tensors.append((info["dtype"], math.prod(info["shape"])))
    return tensors


def weights_size(model_dir: Union[str, pathlib.Path], dtype: Optional[str] = None) -> Optional[int]:
    """The memory in bytes the weights of a local model take once loaded, or
    `None` if unknown.

    Args:
        model_dir:
            A folder with the model's safetensors (or, failing that, .bin) files.
        dtype:
            The dtype the weights are loaded in ("bfloat16", "float16" or
            "float32"), which may differ from the dtype they are stored in
            (e.g. a bf16 checkpoint loaded in float32 takes twice its size on
            disk). If unset, the weights keep the dtype they are stored in.

    The number of elements comes from the headers of the safetensors files.
    Without them (.bin files, or headers that can't be read), the size of the
    files on disk is the estimate, whatever `dtype`.
    """
    directory = pathlib.Path(model_dir)
    if not directory.is_dir():
        return None
    safetensors_files = sorted(directory.glob("*.safetensors"))
    if safetensors_files:
        try:
            tensors = [tensor for path in safetensors_files for tensor in safetensors_tensors(path)]
        except (OSError, ValueError, KeyError, TypeError) as error:
            logger.warning(f"Could not read the safetensors headers of {directory}, using the file sizes: {error}")
        else:
            if dtype is not None:
                return sum(count for _, count in tensors) * DTYPE_SIZES[dtype] or None
            return sum(count * SAFETENSORS_DTYPE_SIZES.get(stored, 4) for stored, count in tensors) or None
    files = safetensors_files or sorted(directory.glob("*.bin"))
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
            The memory in bytes the weights of the model take once loaded
            for training, see `weights_size`.

    Raises:
        ValueError: The configuration asks for more GPUs than are visible
            (with any strategy but "none", which ignores `num_processes`).
    """
    num_gpus = len(gpu_memory)
    strategy = distributed_config.strategy
    requested = distributed_config.num_processes

    if strategy != "none" and requested != "auto" and requested > num_gpus:
        raise ValueError(
            f"num_processes was {requested}, but only {num_gpus} GPU(s) are visible"
        )

    if strategy == "auto":
        available = num_gpus if requested == "auto" else requested
        if available <= 1:
            strategy, reason = "none", f"auto: {num_gpus} GPU(s) visible"
        elif not lora_enabled:
            strategy, reason = "fsdp", "auto: full fine-tuning on several GPUs"
        else:
            smallest = min(gpu_memory[:available])
            if model_weights_size is not None and smallest > 0 and model_weights_size > DDP_MAX_WEIGHTS_FRACTION * smallest:
                strategy, reason = "fsdp", (
                    f"auto: LoRA, but the weights ({model_weights_size / 2**30:.1f} GiB in the dtype they are "
                    f"trained in) take more than "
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
    report_path: Optional[str] = None
    use_cpu: bool = False
    log_dir: Optional[str] = None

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

@dataclasses.dataclass
class TrainingReport:
    """What happened in a training period.

    Attributes:
        timings: The duration of each phase of training, in seconds.
        pairs: What happened to the preference pairs: `pairs` (given),
            `max_length`, `drop_long_pairs`, `longest_pair_tokens` and
            `pairs_too_long` (more tokens than `max_length`; `None` if the
            lengths are unknown), `pairs_trained`, `pairs_dropped` (given but
            not trained on), `pairs_truncated` (trained on with replies cut
            short) and, if the pairs have a `generation` column,
            `generations` and `generations_trained`. Empty if unknown.
    """
    timings: Dict[str, float] = dataclasses.field(default_factory=dict)
    pairs: Dict[str, Any] = dataclasses.field(default_factory=dict)


def warn_about_pairs(pairs: Dict[str, Any]) -> None:
    """Warns about the preference pairs that are dropped or cut short because
    of `max_length`, which the trainer doesn't report itself."""
    if not pairs:
        return
    max_length, longest = pairs.get("max_length"), pairs.get("longest_pair_tokens")
    advice = (
        f" The longest pair has {longest} tokens: a max_length of at least {longest} would fit every pair."
        if longest is not None else ""
    )
    untrained = sorted(set(pairs.get("generations", [])) - set(pairs.get("generations_trained", [])))
    lost = f", including every pair of generation(s) {untrained}" if untrained else ""
    dropped = pairs.get("pairs_dropped") or 0
    too_long = pairs.get("pairs_too_long") or 0
    if pairs.get("drop_long_pairs") and too_long:
        logger.warning(
            f"{too_long} of {pairs['pairs']} preference pairs are dropped: their prompt and longer reply have more "
            f"than max_length ({max_length}) tokens{lost}." + advice
        )
        dropped -= too_long
        lost = ""
    if dropped:
        logger.warning(
            f"{dropped} of {pairs['pairs']} preference pairs are not trained on: their prompt alone has max_length "
            f"({max_length}) tokens or more{lost}." + advice
        )
    if pairs.get("pairs_truncated"):
        logger.warning(
            f"{pairs['pairs_truncated']} of {pairs['pairs_trained']} trained preference pairs have replies cut short "
            f"to fit max_length ({max_length}) tokens: DPO only compares the start of their replies." + advice
        )


def select_pairs_that_fit(
    dataset: datasets.Dataset,
    lengths: Optional[Sequence[int]],
    max_length: Optional[int],
    drop_long_pairs: bool,
) -> Tuple[datasets.Dataset, Dict[str, Any]]:
    """The pairs to train on, and what is known about the pairs before training.

    Args:
        lengths: The number of tokens of each pair (prompt and longer reply),
            or `None` if unknown.

    Returns:
        The pairs of at most `max_length` tokens if `drop_long_pairs` (and the
        lengths are known), otherwise all of them; and `pairs`, `max_length`,
        `drop_long_pairs`, `longest_pair_tokens`, `pairs_too_long` and
        `generations` (see `TrainingReport.pairs`).
    """
    too_long = None
    if lengths is not None and max_length is not None:
        too_long = [index for index, length in enumerate(lengths) if length > max_length]
    info: Dict[str, Any] = {
        "pairs": len(dataset),
        "max_length": max_length,
        "drop_long_pairs": drop_long_pairs,
        "longest_pair_tokens": max(lengths) if lengths else None,
        "pairs_too_long": None if too_long is None else len(too_long),
    }
    if "generation" in dataset.column_names:
        info["generations"] = sorted(set(dataset["generation"]))
    if drop_long_pairs and too_long:
        too_long_set = set(too_long)
        dataset = dataset.select([index for index in range(len(dataset)) if index not in too_long_set])
    return dataset, info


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


def failure_excerpt(lines: Sequence[str]) -> str:
    """The lines of the output of failed training processes that explain the
    failure: the "Root Cause" section of `torchrun`'s summary, which holds the
    traceback of the first process that failed (see `shinka.train.worker`),
    or else the last lines. Long sections keep their first and last lines:
    the process and the exception."""
    start = next(
        (index for index in range(len(lines) - 1, -1, -1) if "Root Cause (first observed failure)" in lines[index]),
        None,
    )
    if start is None:
        return "".join(lines[-FAILURE_TAIL_LINES:])
    section = list(lines[start:])
    if len(section) > FAILURE_EXCERPT_LINES:
        head = FAILURE_EXCERPT_LINES // 4
        tail = FAILURE_EXCERPT_LINES - head
        section = section[:head] + [f"  [... {len(section) - head - tail} lines ...]\n"] + section[-tail:]
    return "".join(section)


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
    tail: collections.deque = collections.deque(maxlen=FAILURE_BUFFER_LINES)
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
            f"The training processes exited with code {return_code} (full output: {log_path}):\n"
            + failure_excerpt(list(tail))
        )


def run_dpo_training(
    dataset: datasets.Dataset,
    model_dir: str,
    checkpoints_dir: str,
    save_dir: str,
    training_config: DPOTrainingConfig,
    gpu_memory: Optional[Sequence[int]] = None,
    use_cpu: bool = False,
    log_dir: Optional[str] = None,
) -> Tuple[TrainingPlan, TrainingReport]:
    """Trains a model with DPO for one training period, in this process or
    with one process per GPU depending on `training_config.distributed`.

    The pairs with more than `max_length` tokens are dropped first, if
    `hyperparameters.drop_long_pairs`.

    The trained model is saved as a full model to `save_dir`, see `launch_dpo`.

    Args:
        gpu_memory:
            The memory of each visible GPU in bytes; read with NVML if unset.
        use_cpu:
            Train on the CPU, in this process or in several (with `gloo`), for
            tests: `gpu_memory` then only gives the number of processes.
        log_dir:
            The folder for the records of the period (the preference pairs,
            the metrics and arguments of training, and with several processes
            their output and specification), e.g. next to the other outputs of
            the run when the checkpoints are on another filesystem;
            `checkpoints_dir` if unset.

    Returns:
        The plan of the period, and its report: the duration of each phase of
        training, and what happened to the preference pairs (those dropped or
        cut short because of `max_length` are also logged as warnings).

    Raises:
        EmptyPreferenceDatasetError: Every pair is longer than `max_length`
            and `drop_long_pairs` is set.
    """
    from .dataset import EmptyPreferenceDatasetError
    from .dpo import launch_dpo, measure_pairs

    if gpu_memory is None:
        gpu_memory = visible_gpu_memory()
    plan = plan_training(
        distributed_config=training_config.distributed,
        hyperparameters=training_config.hyperparameters,
        lora_enabled=training_config.lora.enabled,
        gpu_memory=gpu_memory,
        model_weights_size=weights_size(
            model_dir, dtype=weights_dtype(training_config.hardware, training_config.lora)
        ),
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

    log_dir = log_dir or checkpoints_dir
    pairs_path = pathlib.Path(log_dir) / PREFERENCE_PAIRS_FILE
    pairs_path.parent.mkdir(parents=True, exist_ok=True)
    # every pair, including those that are dropped below
    dataset.to_json(str(pairs_path), lines=True, force_ascii=False)

    hyperparameters = training_config.hyperparameters
    measure_start = time.perf_counter()
    dataset, pairs_info = select_pairs_that_fit(
        dataset,
        measure_pairs(dataset, model_dir),
        max_length=hyperparameters.max_length,
        drop_long_pairs=hyperparameters.drop_long_pairs,
    )
    measure_s = time.perf_counter() - measure_start
    if len(dataset) == 0:
        warn_about_pairs({**pairs_info, "pairs_trained": 0, "pairs_dropped": pairs_info["pairs"]})
        raise EmptyPreferenceDatasetError(
            f"Every preference pair has more than max_length ({hyperparameters.max_length}) tokens "
            f"(the longest has {pairs_info['longest_pair_tokens']}): none is left to train on"
        )

    def build_report(result: Dict[str, Any]) -> TrainingReport:
        trained = result.get("pairs") or {}
        pairs = {**pairs_info, **trained}
        if "pairs_trained" in trained:
            pairs["pairs_dropped"] = pairs_info["pairs"] - trained["pairs_trained"]
        report = TrainingReport(timings={"measure_pairs_s": measure_s, **(result.get("timings") or {})}, pairs=pairs)
        warn_about_pairs(report.pairs)
        return report

    if plan.strategy == "none":
        result = launch_dpo(
            log_dir=log_dir,
            use_cpu=use_cpu,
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
        return plan, build_report(result)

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
        report_path=str(inputs_dir / REPORT_FILE),
        use_cpu=use_cpu,
        log_dir=str(log_dir),
    )
    spec_path = inputs_dir / SPEC_FILE
    spec.save(spec_path)
    if pathlib.Path(log_dir).resolve() != pathlib.Path(checkpoints_dir).resolve():
        spec.save(pathlib.Path(log_dir) / SPEC_FILE)

    run_worker(
        worker_command(spec_path, plan.num_processes),
        log_path=pathlib.Path(log_dir) / LOG_FILE,
        env=worker_env(plan.num_processes),
    )
    total = time.perf_counter() - start

    report_path = pathlib.Path(spec.report_path)
    result = json.loads(report_path.read_text()) if report_path.exists() else {}
    report = build_report(result)
    # includes starting the processes and importing the libraries
    report.timings["total_s"] = total
    return plan, report
