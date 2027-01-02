"""Component test: the full TunaEvolve loop (evolution + DPO training).

Runs the TunaEvolveLauncher on a toy task with a local model that is served
with vLLM during evolution and trained with DPO between evolution periods,
then checks that every period was completed, saved and served.

Requirements:
    - GPU(s) for vLLM and training
    - access to the model weights (`hf auth login` for gated models)

Usage:
    uv run tests/component/tuna_evolve.py --model google/gemma-3-4b-it
    uv run tests/component/tuna_evolve.py --model google/gemma-3-4b-it --generations 8 --no-lora
    uv run tests/component/tuna_evolve.py --model google/gemma-3-12b-it \
        --batch-size 1 --gradient-accumulation-steps 16 --gradient-checkpointing
    uv run tests/component/tuna_evolve.py --model google/gemma-3-12b-it --distributed ddp --tensor-parallel-size 4
"""
import argparse
import asyncio
import datetime
import json
import logging
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, List, NoReturn

import yaml
from dotenv import load_dotenv

TEST_NAME = "tuna_evolve"
COMPONENT_DIR = Path(__file__).resolve().parent
TASKS_DIR = COMPONENT_DIR / "fixtures" / "tasks"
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


def create_checkpoints_dir(root: Path | None, output_dir: Path, model: str) -> Path:
    """The folder for the checkpoints: `<output_dir>/dpo_checkpoints` by default, or
    `<root>/<test>_<timestamp>_<model>` (named like the output folder), e.g.
    `tuna_evolve_20261215_011826_google--gemma-3-12b-it`."""
    if root is None:
        return output_dir / "dpo_checkpoints"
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
#       Test
# ==============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="Hugging Face model id, used for evolution and training")
    parser.add_argument("--task", default="spread_points", help="Toy task in fixtures/tasks")
    parser.add_argument("--generations", type=int, default=6, help="Number of generations, including generation 0")
    parser.add_argument("--generations-per-period", type=int, default=2)
    parser.add_argument("--branches", type=int, default=4, help="Programs per generation")
    parser.add_argument("--patch-types", default="diff,full", help="Comma-separated patch types, sampled uniformly")
    parser.add_argument("--max-patch-attempts", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=None, help="Output token limit (default: the LLM client's)")
    parser.add_argument("--max-parallel-queries", type=int, default=8)
    parser.add_argument(
        "--archive-inspirations",
        type=int,
        default=4,
        help="Inspiration programs from the archive in each prompt (DatabaseConfig.num_archive_inspirations); "
             "fewer make shorter prompts",
    )
    parser.add_argument(
        "--top-k-inspirations",
        type=int,
        default=2,
        help="Inspiration programs among the best in each prompt (DatabaseConfig.num_top_k_inspirations)",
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
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4, help="Preference pairs per training step")
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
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
        help="Root folder for the checkpoints, saved to <root>/tuna_evolve_<timestamp>_<model> "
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
        help="Number of GPUs for ddp and fsdp training, or auto for all the visible ones",
    )
    parser.add_argument(
        "--precompute-ref",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute the reference log-probs once before training (precompute_ref_log_probs)",
    )
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    parser.add_argument("--tensor-parallel-size", type=int, default=1, help="vLLM tensor parallelism")
    parser.add_argument(
        "--vllm-dtype",
        choices=["auto", "bfloat16", "float", "float16", "float32", "half"],
        default=None,
        help="dtype of the served model's weights in vLLM (default: VLLMConfig's)",
    )
    parser.add_argument(
        "--max-model-len",
        type=lambda value: int(value) if value.isdigit() else value,
        default=None,
        help="vLLM context length, as tokens or in vLLM's format, e.g. 4096 or 8K (default: VLLMConfig's)",
    )
    args = parser.parse_args()
    if args.model.startswith("local-"):
        parser.error(f"--model takes a bare Hugging Face model id, the test adds the 'local-' prefix: "
                     f"use --model {args.model.removeprefix('local-')}")
    return args


def check_model_exists(model: str) -> None:
    """Fails early, before generation 0 runs, if `model` cannot be loaded for training."""
    from transformers import AutoConfig

    try:
        AutoConfig.from_pretrained(model)
    except OSError as error:
        raise ValueError(
            f"--model {model} must be a Hugging Face model id or a local folder of weights, "
            f"since the model is served with vLLM and trained (gated models need `hf auth login`)"
        ) from error


def build_launcher(args: argparse.Namespace, output_dir: Path, checkpoints_dir: Path):
    from shinka.core import EvolutionConfig, TunaEvolutionRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig
    from shinka.llm import AsyncClientConfig
    from shinka.train import DPOTrainingConfig, TunaEvolveLauncher
    from shinka.train.configuration import (
        DPOHyperparameters,
        DistributedConfig,
        EvoTuneConfig,
        HardwareConfig,
        LoRAConfig,
    )
    from shinka.vllm import VLLMConfig

    task_dir = TASKS_DIR / args.task
    task = yaml.safe_load((task_dir / "task.yaml").read_text())
    patch_types = args.patch_types.split(",")

    evo_config = EvolutionConfig(
        task_sys_msg=task["task_sys_msg"],
        language=task["language"],
        init_program_path=str(task_dir / task["initial_program"]),
        results_dir=str(output_dir / "evolution"),
        job_type="local",
        patch_types=patch_types,
        patch_type_probs=[1 / len(patch_types)] * len(patch_types),
        num_generations=args.generations,
        num_branches_per_generation=args.branches,
        max_parallel_jobs=args.branches,
        max_patch_attempts=args.max_patch_attempts,
        # the launcher serves the model being trained, so it must be the only model
        llm_models=[f"local-{args.model}"],
        llm_kwargs={"max_tokens": args.max_tokens} if args.max_tokens is not None else {},
        embedding_model=None,
        async_llm_client_config=AsyncClientConfig(
            max_parallel_queries=[args.max_parallel_queries],
            min_seconds_between_api_requests=[0.1],  # must be > 0 (rate limiter)
        ),
    )
    db_config = DatabaseConfig(
        db_path="evolution_db.sqlite",
        num_islands=2,
        archive_size=20,
        num_archive_inspirations=args.archive_inspirations,
        num_top_k_inspirations=args.top_k_inspirations,
    )
    job_config = LocalJobConfig(eval_program_path=str(task_dir / task["evaluator"]))
    training_config = DPOTrainingConfig(
        model_id=args.model,
        base_output_dir=str(checkpoints_dir),
        # the records of training stay with the outputs, even when the checkpoints are elsewhere
        log_dir=str(output_dir / "training_logs"),
        logging_steps=1,
        evotune=EvoTuneConfig(
            training_enabled=True,
            num_generations_per_period=args.generations_per_period,
            dataset_window=args.dataset_window,
            percentile_threshold_for_chosen_program=args.chosen_percentile,
        ),
        hardware=HardwareConfig(
            fp16=args.precision == "fp16",
            bf16=args.precision == "bf16",
            gradient_checkpointing=args.gradient_checkpointing,
        ),
        hyperparameters=DPOHyperparameters(
            epochs=args.epochs,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            max_length=args.max_length,
            precompute_ref_log_probs=args.precompute_ref,
            drop_long_pairs=args.drop_long_pairs,
        ),
        lora=LoRAConfig(enabled=args.lora, target_modules=["q_proj", "v_proj", "k_proj", "o_proj"]),
        distributed=DistributedConfig(strategy=args.distributed, num_processes=args.num_processes),
    )
    vllm_config = VLLMConfig(
        gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=args.tensor_parallel_size,
        log_dir=output_dir / "vllm_logs",
        **({"max_model_len": args.max_model_len} if args.max_model_len is not None else {}),
        **({"dtype": args.vllm_dtype} if args.vllm_dtype is not None else {}),
    )

    runner = TunaEvolutionRunner(evo_config=evo_config, job_config=job_config, db_config=db_config, verbose=True)
    return TunaEvolveLauncher(
        evolution_runner=runner,
        training_config=training_config,
        vllm_config=vllm_config,
        verbose=True,
    )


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
    check_model_exists(args.model)
    # ProgramDatabase always creates an OpenAI embedding client, which fails
    # without an API key, even when no embedding model is used (as here)
    os.environ.setdefault("OPENAI_API_KEY", "placeholder-not-used")

    from shinka.vllm import VLLMServer

    checkpoints_dir = create_checkpoints_dir(args.dpo_checkpoints, output_dir, args.model)
    logger.info(f"Checkpoints: {checkpoints_dir}")
    launcher = build_launcher(args, output_dir, checkpoints_dir)
    runner = launcher.evolution_runner

    # record which model each vLLM server serves
    served_models: List[str] = []
    original_start = VLLMServer.start

    def recording_start(server, *start_args, **start_kwargs):
        served_models.append(str(server.model_path_or_id))
        return original_start(server, *start_args, **start_kwargs)

    VLLMServer.start = recording_start
    try:
        asyncio.run(launcher.launch())
    finally:
        VLLMServer.start = original_start

    # ==========================================================================
    #       Checks
    # ==========================================================================
    checks = Checks(output_dir)
    per_period = args.generations_per_period
    # generation 0 is evaluated by `start`, then each evolution period adds `per_period`
    # generations, and a training period follows every evolution period but the last
    expected_trainings = math.ceil((args.generations - 1) / per_period) - 1

    checks.check(
        f"all {args.generations} generations completed",
        runner.completed_generations == args.generations,
        f"completed={runner.completed_generations}",
    )
    expected_models = [launcher._save_dir(period_index=i) for i in range(expected_trainings + 1)]
    checks.check(
        f"the base model and the model of each of the {expected_trainings} training period(s) were served",
        served_models == expected_models,
        f"served: {served_models}",
    )
    for period_index in range(expected_trainings + 1):
        directory = launcher._save_path(period_index=period_index)
        files = {p.name for p in directory.iterdir()} if directory.is_dir() else set()
        checks.check(
            f"{directory.relative_to(checkpoints_dir)} holds a full model",
            "config.json" in files and "adapter_config.json" not in files,
            f"files: {sorted(files)}",
        )

    programs = [p for p in runner.db.get_all_programs() if p.generation > 0]
    correct = [p for p in programs if p.correct]
    checks.check("at least one evolved program is correct", bool(correct), f"{len(correct)}/{len(programs)} correct")
    by_period: Dict[int, List] = {}
    for p in programs:
        by_period.setdefault((p.generation - 1) // per_period, []).append(p)
    for period, period_programs in sorted(by_period.items()):
        period_correct = [p for p in period_programs if p.correct]
        logger.info(
            f"Evolution period {period}: {len(period_correct)}/{len(period_programs)} correct, best score "
            f"{max((p.combined_score for p in period_correct), default=float('nan')):.4f}"
        )

    from shinka.train.launcher import PERIOD_TIMINGS_FILE, check_no_previous_training

    timings_path = output_dir / "training_logs" / PERIOD_TIMINGS_FILE
    period_timings = (
        [json.loads(line) for line in timings_path.read_text().splitlines()] if timings_path.exists() else []
    )
    trained_periods = [t for t in period_timings if "training_s" in t]
    checks.check(
        f"the durations of every period are recorded in {PERIOD_TIMINGS_FILE}",
        len(period_timings) == expected_trainings + 1 and len(trained_periods) == expected_trainings,
        f"{len(period_timings)} period(s), {len(trained_periods)} with training",
    )
    for t in trained_periods:
        logger.info(
            f"Period {t['period']}: evolution {t['evolution_s']:.0f}s, vLLM start-up {t['vllm_startup_s']:.0f}s, "
            f"training {t['training_s']:.0f}s with {t['training_strategy']} on {t['training_processes']} process(es) "
            f"({', '.join(f'{k} {v:.0f}s' for k, v in t['training_phases_s'].items())})"
        )
    for t in trained_periods:
        pairs = t.get("training_pairs") or {}
        # the generations of the evolution period just before this training
        new_generations = set(range(t["period"] * per_period + 1, (t["period"] + 1) * per_period + 1))
        new_in_dataset = new_generations & set(pairs.get("generations", []))
        new_trained = new_generations & set(pairs.get("generations_trained", []))
        checks.check(
            f"training after evolution period {t['period']} trains on the pairs of its generations",
            bool(pairs) and new_trained == new_in_dataset,
            f"generations with pairs: {sorted(new_in_dataset)}, trained on: {sorted(new_trained)}; "
            f"{pairs.get('pairs_trained')}/{pairs.get('pairs')} pairs trained, {pairs.get('pairs_dropped')} dropped, "
            f"{pairs.get('pairs_truncated')} truncated, longest {pairs.get('longest_pair_tokens')} tokens "
            f"(max_length {pairs.get('max_length')})",
        )

    if args.distributed != "auto":
        strategies = sorted({t["training_strategy"] for t in trained_periods})
        checks.check(
            f"every training period used the {args.distributed} strategy",
            strategies == [args.distributed],
            f"strategies: {strategies}",
        )

    # period_timings.jsonl is in the same folder: only the folders of the periods count
    training_logs = sorted(
        path.name for path in (output_dir / "training_logs").glob("period_*") if path.is_dir()
    )
    expected_logs = [launcher._period_name(i) for i in range(1, expected_trainings + 1)]
    checks.check(
        "the records of every training period are in training_logs/",
        training_logs == expected_logs
        and all((output_dir / "training_logs" / name / "trainer_state.json").exists() for name in training_logs),
        f"folders: {training_logs}, expected {expected_logs}",
    )

    try:
        check_no_previous_training(launcher.training_config)
        refused = False
    except ValueError:
        refused = True
    checks.check("the launcher refuses to reuse this checkpoint folder", refused)
    checks.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.error("Component test crashed:\n" + traceback.format_exc())
        sys.exit(EXIT_FAILED)
