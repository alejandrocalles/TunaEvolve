"""Component test: DPO training on a real model.

Builds a preference dataset from synthetic programs (fixtures/preferences),
trains the model like the launcher does (`run_dpo_training`) for one or more
periods (each period starting from the model saved by the previous one), and
checks the saved models. With --serve, the final model is also served with
vLLM and queried through the same client code as the runner.

With several GPUs, --distributed chooses how training uses them: in this
process (none), or with one process per GPU (ddp, fsdp); auto chooses like
the launcher does.

Requirements:
    - a GPU with enough memory for the model (or several, for ddp and fsdp)
    - access to the model weights (`hf auth login` for gated models)

Usage:
    uv run tests/component/dpo_training.py --model google/gemma-3-4b-it
    uv run tests/component/dpo_training.py --model google/gemma-3-4b-it --periods 2 --serve
    uv run tests/component/dpo_training.py --model google/gemma-3-4b-it --no-lora
    uv run tests/component/dpo_training.py --model google/gemma-3-4b-it --distributed ddp
    uv run tests/component/dpo_training.py --model google/gemma-3-12b-it --distributed fsdp --no-lora
"""
import argparse
import datetime
import json
import logging
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

import yaml
from dotenv import load_dotenv

TEST_NAME = "dpo_training"
COMPONENT_DIR = Path(__file__).resolve().parent
PREFERENCES_DIR = COMPONENT_DIR / "fixtures" / "preferences"
OUTPUTS_DIR = COMPONENT_DIR / "outputs"
REPO_ROOT = COMPONENT_DIR.parent.parent

load_dotenv(REPO_ROOT / ".env")

EXIT_PASSED, EXIT_FAILED, EXIT_SKIPPED = 0, 1, 77

logger = logging.getLogger(TEST_NAME)


# ==============================================================================
#       Test harness
# ==============================================================================

def create_output_dir() -> Path:
    output_dir = OUTPUTS_DIR / TEST_NAME / datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True)
    return output_dir


def create_checkpoints_dir(root: Optional[Path], output_dir: Path, model: str) -> Path:
    """The folder for the checkpoints: the output folder by default, or
    `<root>/<test>_<timestamp>_<model>` (named like the output folder), e.g.
    `dpo_training_20261215_011826_google--gemma-3-12b-it`."""
    if root is None:
        return output_dir
    model_name = Path(model).name if Path(model).is_dir() else model.strip("/").replace("/", "--")
    checkpoints_dir = root.expanduser().resolve() / f"{TEST_NAME}_{output_dir.name}_{model_name}"
    checkpoints_dir.mkdir(parents=True)
    return checkpoints_dir


def setup_logging(output_dir: Path) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "component_test.log")],
        force=True,
    )


def skip(reason: str) -> NoReturn:
    logger.warning(f"SKIPPED: {reason}")
    sys.exit(EXIT_SKIPPED)


class Checks:
    def __init__(self, output_dir: Path):
        self.output_dir = output_dir
        self.results: List[Dict[str, Any]] = []

    def check(self, description: str, passed: bool, details: str = "") -> None:
        self.results.append({"check": description, "passed": bool(passed), "details": details})
        log = logger.info if passed else logger.error
        log(f"[{'PASS' if passed else 'FAIL'}] {description}" + (f" ({details})" if details else ""))

    def finish(self) -> NoReturn:
        failed = [r for r in self.results if not r["passed"]]
        status = "FAILED" if failed or not self.results else "PASSED"
        lines = [f"{TEST_NAME}: {status} ({len(self.results) - len(failed)}/{len(self.results)} checks)"]
        lines += [f"{'PASS' if r['passed'] else 'FAIL'}  {r['check']}" + (f"  ({r['details']})" if r["details"] else "")
                  for r in self.results]
        (self.output_dir / "summary.txt").write_text("\n".join(lines) + "\n")
        logger.info("\n" + "\n".join(lines) + f"\nOutputs: {self.output_dir}")
        sys.exit(EXIT_FAILED if status == "FAILED" else EXIT_PASSED)


# ==============================================================================
#       Synthetic data
# ==============================================================================

def load_preference_programs(name: str) -> List[Any]:
    """Loads fixtures/preferences/<name>.yaml as `database.Program` objects
    whose metadata matches what the runner stores (see the file's header)."""
    from shinka.database import Program

    data = yaml.safe_load((PREFERENCES_DIR / f"{name}.yaml").read_text())
    programs = []
    for generation in data["generations"]:
        for branch_id, branch in enumerate(generation["branches"]):
            metadata: Dict[str, Any] = {}
            if branch.get("replies"):
                history = [{"role": "user", "content": generation["user_msg"]}]
                for index, reply in enumerate(branch["replies"]):
                    if index > 0:
                        history.append({"role": "user", "content": data["feedback_msg"]})
                    history.append({"role": "assistant", "content": reply})
                metadata = {
                    "llm_result": {"system_msg": data["system_msg"], "new_msg_history": history},
                    "first_reply_status": branch["first_reply_status"],
                }
            programs.append(Program(
                id=str(uuid.uuid4()),
                code="",
                generation=generation["generation"],
                branch_id=branch_id,
                correct=branch["correct"],
                combined_score=branch.get("combined_score"),  # null for an incorrect program
                metadata=metadata,
            ))
    return programs


# ==============================================================================
#       Test
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id")
    parser.add_argument("--preferences", default="spread_points", help="Synthetic programs in fixtures/preferences")
    parser.add_argument("--periods", type=int, default=1, help="Number of consecutive training periods")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--max-length", type=int, default=8192, help="Max tokens of prompt + response in training")
    parser.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True, help="Train LoRA adapters")
    parser.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16", help="Training precision")
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Recompute activations in training to save GPU memory (slower)",
    )
    parser.add_argument(
        "--dpo-checkpoints",
        type=Path,
        default=None,
        help="Root folder for the checkpoints, saved to <root>/dpo_training_<timestamp>_<model> "
             "(default: the run's output folder)",
    )
    parser.add_argument(
        "--distributed",
        choices=["auto", "none", "ddp", "fsdp"],
        default="auto",
        help="How training uses several GPUs (DistributedConfig.strategy)",
    )
    parser.add_argument(
        "--num-processes",
        type=lambda value: value if value == "auto" else int(value),
        default="auto",
        help="Number of GPUs for ddp and fsdp, or auto for all the visible ones",
    )
    parser.add_argument(
        "--keep-global-batch-size",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="With several processes, keep batch-size * gradient-accumulation-steps pairs per update",
    )
    parser.add_argument(
        "--precompute-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute the reference log-probs once before training (precompute_ref_log_probs)",
    )
    parser.add_argument("--fsdp-cpu-offload", action="store_true", help="Offload FSDP's shards to the CPU")
    parser.add_argument(
        "--save-epoch-checkpoints",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Save a checkpoint at the end of every epoch",
    )
    parser.add_argument(
        "--dataset-window",
        type=int,
        default=None,
        help="Only train on the pairs of the last N generations (EvoTuneConfig.dataset_window; default: all)",
    )
    parser.add_argument(
        "--chosen-percentile",
        type=float,
        default=None,
        help="Drop the pairs whose chosen program scores below this percentile, in [0, 1], of the correct programs "
             "(EvoTuneConfig.percentile_threshold_for_chosen_program; default: keep every pair)",
    )
    parser.add_argument(
        "--drop-long-pairs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Drop the pairs longer than --max-length before training, rather than train on cut replies",
    )
    parser.add_argument("--serve", action="store_true", help="Serve the final model with vLLM and query it")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="For --serve")
    parser.add_argument(
        "--vllm-dtype",
        choices=["auto", "bfloat16", "float", "float16", "float32", "half"],
        default=None,
        help="dtype of the served model's weights in vLLM (default: VLLMConfig's); for --serve",
    )
    parser.add_argument(
        "--max-model-len",
        type=lambda value: int(value) if value.isdigit() else value,
        default=None,
        help="vLLM context length, as tokens or in vLLM's format, e.g. 4096 or 8K (default: VLLMConfig's); for --serve",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = create_output_dir()
    setup_logging(output_dir)
    (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2, default=str))

    import torch
    from shinka.utils.cuda_env import diagnose

    cuda = diagnose()
    if not cuda.gpus:
        skip("requires a GPU" + (f"\n{cuda.format()}" if cuda.errors else ""))
    if cuda.errors or not torch.cuda.is_available():
        logger.error(f"FAILED: a GPU was found, but it can't be used\n{cuda.format()}")
        sys.exit(EXIT_FAILED)

    from shinka.train.configuration import (
        DPOHyperparameters,
        DPOTrainingConfig,
        DistributedConfig,
        HardwareConfig,
        LoRAConfig,
    )
    from shinka.train.dataset import build_dpo_dataset
    from shinka.train.distributed import run_dpo_training

    hyperparameters = DPOHyperparameters(
        beta=0.1,
        learning_rate=5e-6,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        epochs=args.epochs,
        lr_scheduler="cosine",
        warmup_ratio=0.1,
        max_length=args.max_length,
        precompute_ref_log_probs=args.precompute_ref,
        drop_long_pairs=args.drop_long_pairs,
    )
    hardware = HardwareConfig(
        fp16=args.precision == "fp16",
        bf16=args.precision == "bf16",
        gradient_checkpointing=args.gradient_checkpointing,
    )
    lora = LoRAConfig(
        enabled=args.lora,
        r=16,
        alpha=32,
        dropout=0.05,
        target_modules=["q_proj", "v_proj", "k_proj", "o_proj"],
    )
    distributed = DistributedConfig(
        strategy=args.distributed,
        num_processes=args.num_processes,
        keep_global_batch_size=args.keep_global_batch_size,
        fsdp_config={"cpu_offload": True} if args.fsdp_cpu_offload else {},
    )
    checks = Checks(output_dir)

    # ==========================================================================
    #       Dataset
    # ==========================================================================
    programs = load_preference_programs(args.preferences)
    dataset = build_dpo_dataset(
        programs,
        save_path=output_dir / "dataset",
        dataset_window=args.dataset_window,
        percentile_threshold_for_chosen_program=args.chosen_percentile,
    )
    first_replies = {
        p.metadata["llm_result"]["new_msg_history"][1]["content"]
        for p in programs if p.metadata.get("llm_result")
    }
    responses = [row["chosen"][0]["content"] for row in dataset] + [row["rejected"][0]["content"] for row in dataset]
    checks.check("the preference dataset is not empty", len(dataset) > 0, f"{len(dataset)} pairs")
    checks.check(
        "all responses answer the original prompt (no replies to error feedback)",
        all(response in first_replies for response in responses),
    )
    checks.check(
        "all prompts are [system, user]",
        all([m["role"] for m in row["prompt"]] == ["system", "user"] for row in dataset),
    )

    # ==========================================================================
    #       Training periods
    # ==========================================================================
    checkpoints_root = create_checkpoints_dir(args.dpo_checkpoints, output_dir, args.model)
    logger.info(f"Checkpoints: {checkpoints_root}")
    training_config = DPOTrainingConfig(
        model_id=args.model,
        base_output_dir=str(checkpoints_root),
        logging_steps=1,
        save_epoch_checkpoints=args.save_epoch_checkpoints,
        hardware=hardware,
        hyperparameters=hyperparameters,
        lora=lora,
        distributed=distributed,
    )
    expected_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16 if args.lora else torch.float32}.get(
        args.precision, torch.float32
    )
    timings_per_period = []
    model_dir = args.model
    for period in range(1, args.periods + 1):
        checkpoints_dir = checkpoints_root / f"period_{period}"
        save_dir = checkpoints_dir / "latest"
        # the records of training stay with the outputs, even when the checkpoints are elsewhere
        log_dir = output_dir / "training_logs" / f"period_{period}"
        logger.info(f"Training period {period}: {model_dir} -> {save_dir} (logs: {log_dir})")
        start = time.time()
        plan, report = run_dpo_training(
            dataset=dataset,
            model_dir=str(model_dir),
            checkpoints_dir=str(checkpoints_dir),
            save_dir=str(save_dir),
            training_config=training_config,
            log_dir=str(log_dir),
        )
        elapsed = time.time() - start
        timings_per_period.append(
            {"period": period, "strategy": plan.strategy, "total_s": elapsed, **report.timings, "pairs": report.pairs}
        )
        logger.info(
            f"Period {period} took {elapsed:.0f}s with {plan.describe()}; phases: "
            + ", ".join(f"{name} {value:.0f}s" for name, value in report.timings.items())
        )
        checks.check(
            f"period {period}: every preference pair is trained on, none cut short (max_length {args.max_length})",
            report.pairs.get("pairs_trained") == len(dataset)
            and report.pairs.get("pairs_truncated") == 0,
            f"pairs: {report.pairs}",
        )
        log_training_metrics(log_dir)
        records = {"trainer_state.json", "training_args.json", "preference_pairs.jsonl"}
        if plan.strategy != "none":
            records |= {"dpo_worker.log", "spec.json"}
        present = {path.name for path in log_dir.iterdir()} if log_dir.is_dir() else set()
        checks.check(
            f"period {period}: the records of training are in the logs folder",
            records <= present,
            f"missing: {sorted(records - present)}",
        )

        if args.distributed != "auto":
            checks.check(
                f"period {period}: trained with the {args.distributed} strategy",
                plan.strategy == args.distributed,
                plan.describe(),
            )
        if plan.strategy != "none":
            import psutil

            leftovers = psutil.Process().children(recursive=True)
            checks.check(
                f"period {period}: the training processes exited",
                not leftovers,
                f"still running: {[p.pid for p in leftovers]}",
            )

        files = {path.name for path in save_dir.iterdir()} if save_dir.is_dir() else set()
        checks.check(
            f"period {period}: a full model is saved (config and weights, no adapter)",
            "config.json" in files and any(f.endswith(".safetensors") for f in files)
            and "adapter_config.json" not in files,
            f"files: {sorted(files)}",
        )
        previous, current = language_model_weight(model_dir), language_model_weight(save_dir)
        checks.check(
            f"period {period}: the saved weights are in the training dtype",
            current is not None and current.dtype == expected_dtype,
            f"{None if current is None else current.dtype}, expected {expected_dtype}",
        )
        checks.check(
            f"period {period}: the weights changed",
            previous is not None and current is not None
            and not torch.equal(previous.float(), current.float()),
            "compared the first q_proj weight of the language model; few optimizer steps "
            "(small dataset, warmup starting at a learning rate of 0) can leave it unchanged",
        )
        allocated = torch.cuda.memory_allocated() / 2**30
        checks.check(
            f"period {period}: GPU memory is released after training",
            allocated < 1.0,
            f"{allocated:.2f} GiB still allocated",
        )
        model_dir = save_dir

    (output_dir / "timings.json").write_text(json.dumps(timings_per_period, indent=2))

    # ==========================================================================
    #       Serving
    # ==========================================================================
    if args.serve:
        serve_and_query(args, model_dir, programs, output_dir, checks)

    checks.finish()


def log_training_metrics(log_dir: Path) -> None:
    """Logs the first and last training metrics from the trainer state."""
    states = [log_dir / "trainer_state.json"]
    if not states[0].exists():
        logger.warning(f"No trainer state found in {log_dir}")
        return
    history = [entry for entry in json.loads(states[-1].read_text())["log_history"] if "loss" in entry]
    keys = ["loss", "rewards/margins", "rewards/accuracies"]
    for label, entry in [("first", history[0]), ("last", history[-1])] if history else []:
        logger.info(f"Training metrics ({label} step): " + ", ".join(f"{k}={entry.get(k)}" for k in keys))


def language_model_weight(model_dir) -> Optional[Any]:
    """Reads the first q_proj weight of the language model from the
    safetensors files, without loading the model."""
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    directory = Path(model_dir)
    if not directory.is_dir():
        directory = Path(snapshot_download(str(model_dir), allow_patterns=["*.safetensors", "*.json"]))
    for path in sorted(directory.glob("*.safetensors")):
        with safe_open(str(path), framework="pt") as f:
            keys = sorted(k for k in f.keys() if k.endswith("layers.0.self_attn.q_proj.weight") and "vision" not in k)
            if keys:
                return f.get_tensor(keys[0])
    logger.warning(f"No q_proj weight found in {directory}")
    return None


def serve_and_query(args: argparse.Namespace, model_dir: Path, programs: List, output_dir: Path, checks: Checks) -> None:
    """Serves the trained model like the launcher does and queries it like the runner does."""
    from shinka.llm.query import query, sample_model_kwargs
    from shinka.vllm import VLLMConfig, VLLMServer
    from shinka.llm.client import set_local_vllm_server

    conversation = next(p.metadata["llm_result"] for p in programs if p.metadata.get("llm_result"))
    server = VLLMServer(
        model_path_or_id=str(model_dir),
        served_model_name=args.model,
        config=VLLMConfig(
            gpu_memory_utilization=args.gpu_memory_utilization,
            log_dir=output_dir / "vllm_logs",
            **({"max_model_len": args.max_model_len} if args.max_model_len is not None else {}),
            **({"dtype": args.vllm_dtype} if args.vllm_dtype is not None else {}),
        ),
    )
    with server:
        set_local_vllm_server(server.base_url, server.api_key)
        kwargs = sample_model_kwargs(model_names=f"local-{args.model}", temperatures=0.75, max_tokens=2048)
        result = query(
            msg=conversation["new_msg_history"][0]["content"],
            system_msg=conversation["system_msg"],
            msg_history=[],
            **kwargs,
        )
    content = getattr(result, "content", None)
    logger.info(f"Reply of the trained model:\n{content}")
    checks.check("the trained model is served by vLLM and replies", bool(content))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.error("Component test crashed:\n" + traceback.format_exc())
        sys.exit(EXIT_FAILED)
