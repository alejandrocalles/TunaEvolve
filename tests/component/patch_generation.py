"""Component test: patch generation with real models.

Runs the TunaEvolutionRunner (evolution only, no training) on a toy task for a
few generations, records every LLM query, and checks how reliably the model
produces valid patches.

Requirements:
    - the API key(s) of the chosen model(s), or
    - a GPU for a local model ("local-<Hugging Face id>"), which is served with vLLM.

Usage:
    uv run tests/component/patch_generation.py --model gpt-5.6
    uv run tests/component/patch_generation.py --model local-google/gemma-3-4b-it
    uv run tests/component/patch_generation.py --model gpt-5.6 --patch-types full --max-tokens 32768
"""
import argparse
import asyncio
import datetime
import json
import logging
import os
import sys
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, NoReturn, Optional

import yaml
from dotenv import load_dotenv

TEST_NAME = "patch_generation"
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
#       Requirements
# ==============================================================================

def required_env_vars(model_names: List[str]) -> List[str]:
    from shinka.llm.models.pricing import CLAUDE_MODELS, DEEPSEEK_MODELS, GEMINI_MODELS, OPENAI_MODELS

    env_vars = set()
    for name in model_names:
        if name.startswith("local-"):
            continue
        elif name.startswith("azure-"):
            env_vars.update(["AZURE_OPENAI_API_KEY", "AZURE_API_ENDPOINT"])
        elif name in OPENAI_MODELS:
            env_vars.add("OPENAI_API_KEY")
        elif name in CLAUDE_MODELS:
            env_vars.add("ANTHROPIC_API_KEY")
        elif name in GEMINI_MODELS:
            env_vars.add("GEMINI_API_KEY")
        elif name in DEEPSEEK_MODELS:
            env_vars.add("DEEPSEEK_API_KEY")
        else:
            raise ValueError(f"Unknown model {name}: add it to shinka/llm/models/pricing.py")
    return sorted(env_vars)


def check_requirements(model_names: List[str]) -> None:
    missing = [name for name in required_env_vars(model_names) if not os.environ.get(name)]
    if missing:
        skip(f"missing environment variable(s): {', '.join(missing)}")
    if any(name.startswith("local-") for name in model_names):
        import torch
        from shinka.utils.cuda_env import diagnose

        cuda = diagnose()
        if not cuda.gpus:
            skip("a local model requires a GPU" + (f"\n{cuda.format()}" if cuda.errors else ""))
        if cuda.errors or not torch.cuda.is_available():
            logger.error(f"FAILED: a GPU was found, but it can't be used\n{cuda.format()}")
            sys.exit(EXIT_FAILED)
    # ProgramDatabase always creates an OpenAI embedding client, which fails
    # without an API key, even when no embedding model is used (as here)
    os.environ.setdefault("OPENAI_API_KEY", "placeholder-not-used")


# ==============================================================================
#       Test
# ==============================================================================

class QueryRecorder:
    """Wraps `AsyncLLMClient.query` to record the outcome of every query,
    including the retries that are not stored in the program database."""

    def __init__(self, llm):
        self.records: List[Dict[str, Any]] = []
        self._query = llm.query
        llm.query = self.query

    async def query(self, *args, **kwargs):
        result = await self._query(*args, **kwargs)
        if result is None:
            outcome = "failed"
        elif result.incomplete_reason is not None:
            outcome = f"incomplete ({result.incomplete_reason})"
        elif not result.content:
            outcome = "empty"
        else:
            outcome = "ok"
        token_limit = None
        if result is not None:
            token_limit = result.kwargs.get("max_output_tokens") or result.kwargs.get("max_tokens")
        self.records.append({
            "outcome": outcome,
            "output_tokens": getattr(result, "output_tokens", None),
            "token_limit": token_limit,
            "reached_token_limit": bool(token_limit and result.output_tokens >= token_limit),
        })
        return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", dest="models", action="append", required=True,
                        help="Model name as in shinka/llm/models/pricing.py, or local-<HF id>; repeat for several models")
    parser.add_argument("--task", default="spread_points", help="Toy task in fixtures/tasks")
    parser.add_argument("--generations", type=int, default=3, help="Number of generations, including generation 0")
    parser.add_argument("--branches", type=int, default=4, help="Programs per generation")
    parser.add_argument("--patch-types", default="diff,full", help="Comma-separated patch types, sampled uniformly")
    parser.add_argument("--max-patch-attempts", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=None, help="Output token limit (default: the LLM client's)")
    parser.add_argument("--reasoning-effort", default=None, help="Reasoning effort of reasoning models (default: auto)")
    parser.add_argument("--max-parallel-queries", type=int, default=4)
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
    parser.add_argument("--min-seconds-between-requests", type=float, default=1.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="For a local model")
    parser.add_argument(
        "--vllm-dtype",
        choices=["auto", "bfloat16", "float", "float16", "float32", "half"],
        default=None,
        help="dtype of the served model's weights in vLLM (default: VLLMConfig's); for a local model",
    )
    parser.add_argument(
        "--max-model-len",
        type=lambda value: int(value) if value.isdigit() else value,
        default=None,
        help="vLLM context length, as tokens or in vLLM's format, e.g. 4096 or 8K (default: VLLMConfig's); for a local model",
    )
    parser.add_argument("--min-valid-fraction", type=float, default=0.75,
                        help="Minimum fraction of programs that must end with a valid patch")
    parser.add_argument("--min-first-reply-fraction", type=float, default=0.5,
                        help="Minimum fraction of programs whose first reply must be a valid patch")
    parser.add_argument("--allow-incomplete", action="store_true",
                        help="Do not fail when the provider reports replies as incomplete")
    return parser.parse_args()


def build_runner(args: argparse.Namespace, output_dir: Path):
    from shinka.core import EvolutionConfig, TunaEvolutionRunner
    from shinka.database import DatabaseConfig
    from shinka.launch import LocalJobConfig
    from shinka.llm import AsyncClientConfig

    task_dir = TASKS_DIR / args.task
    task = yaml.safe_load((task_dir / "task.yaml").read_text())
    patch_types = args.patch_types.split(",")
    llm_kwargs: Dict[str, Any] = {}
    if args.max_tokens is not None:
        llm_kwargs["max_tokens"] = args.max_tokens
    if args.reasoning_effort is not None:
        llm_kwargs["reasoning_efforts"] = args.reasoning_effort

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
        llm_models=args.models,
        llm_kwargs=llm_kwargs,
        embedding_model=None,
        async_llm_client_config=AsyncClientConfig(
            max_parallel_queries=[args.max_parallel_queries] * len(args.models),
            min_seconds_between_api_requests=[args.min_seconds_between_requests] * len(args.models),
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
    return TunaEvolutionRunner(evo_config=evo_config, job_config=job_config, db_config=db_config, verbose=True)


def main() -> None:
    args = parse_args()
    output_dir = create_output_dir()
    setup_logging(output_dir)
    (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2))

    local_models = [m for m in args.models if m.startswith("local-")]
    if len(local_models) > 1:
        raise ValueError("At most one local model is supported: a single vLLM server is started on port 8000")
    check_requirements(args.models)

    runner = build_runner(args, output_dir)
    recorder = QueryRecorder(runner.llm)

    async def evolve() -> None:
        await runner.start()
        await runner.run(num_steps=args.generations)

    if local_models:
        from shinka.vllm import VLLMConfig, VLLMServer
        from shinka.llm.client import set_local_vllm_server

        model_id = local_models[0].split("local-", 1)[1]
        server = VLLMServer(
            model_path_or_id=model_id,
            served_model_name=model_id,
            config=VLLMConfig(
                gpu_memory_utilization=args.gpu_memory_utilization,
                log_dir=output_dir / "vllm_logs",
                **({"max_model_len": args.max_model_len} if args.max_model_len is not None else {}),
                **({"dtype": args.vllm_dtype} if args.vllm_dtype is not None else {}),
            ),
        )
        with server:
            set_local_vllm_server(server.base_url, server.api_key)
            asyncio.run(evolve())
    else:
        asyncio.run(evolve())

    report(runner, recorder, args, output_dir)


def report(runner, recorder: QueryRecorder, args: argparse.Namespace, output_dir: Path) -> None:
    checks = Checks(output_dir)
    programs = sorted(runner.db.get_all_programs(), key=lambda p: (p.generation, p.branch_id))
    initial_score: Optional[float] = next((p.combined_score for p in programs if p.generation == 0), None)
    evolved = [p for p in programs if p.generation > 0]

    rows = []
    for p in evolved:
        metadata = p.metadata or {}
        rows.append({
            "generation": p.generation,
            "branch": p.branch_id,
            "patch_type": metadata.get("patch_type"),
            "patch_attempt": metadata.get("patch_attempt", 0),
            "novelty_attempt": metadata.get("novelty_attempt"),
            "first_reply_status": metadata.get("first_reply_status"),
            "correct": bool(p.correct),
            "score": p.combined_score,
            "evaluation": (metadata.get("evaluation") or {}).get("status"),
            "error": metadata.get("error_attempt"),
        })
    logger.info("Programs (attempt = patch attempt of the valid patch, 0 = no valid patch):\n" + "\n".join(
        f"  gen {r['generation']} branch {r['branch']}: {r['patch_type']:<5} attempt={r['patch_attempt']} "
        f"first_reply={r['first_reply_status']} correct={r['correct']} evaluation={r['evaluation']} "
        f"score={'none' if r['score'] is None else format(r['score'], '.4f')}"
        + (f" error={str(r['error'])[:120]!r}" if r["error"] else "")
        for r in rows
    ))
    outcomes = Counter(record["outcome"] for record in recorder.records)
    reached_limit = sum(record["reached_token_limit"] for record in recorder.records)
    logger.info(f"LLM queries: {len(recorder.records)} {dict(outcomes)}")
    if reached_limit:
        logger.warning(f"{reached_limit} replies reached the output token limit (their output may be cut off)")

    (output_dir / "report.json").write_text(json.dumps(
        {"programs": rows, "queries": recorder.records, "initial_score": initial_score}, indent=2, default=str,
    ))

    expected = (args.generations - 1) * args.branches
    checks.check(
        f"all {args.generations} generations completed",
        runner.completed_generations == args.generations and len(evolved) == expected,
        f"completed={runner.completed_generations}, programs={len(evolved)}/{expected}",
    )
    if not rows:
        checks.finish()

    valid = sum(1 for r in rows if r["patch_attempt"])
    checks.check(
        f"at least {args.min_valid_fraction:.0%} of programs end with a valid patch",
        valid / len(rows) >= args.min_valid_fraction,
        f"{valid}/{len(rows)}",
    )
    first_valid = sum(1 for r in rows if r["first_reply_status"] == "valid_patch")
    checks.check(
        f"at least {args.min_first_reply_fraction:.0%} of first replies are valid patches",
        first_valid / len(rows) >= args.min_first_reply_fraction,
        f"{first_valid}/{len(rows)}",
    )
    checks.check("no LLM query failed", outcomes["failed"] == 0, f"{outcomes['failed']} failed")
    checks.check("no empty replies", outcomes["empty"] == 0, f"{outcomes['empty']} empty")
    if not args.allow_incomplete:
        incomplete = sum(n for outcome, n in outcomes.items() if outcome.startswith("incomplete"))
        checks.check("no replies reported as incomplete", incomplete == 0, f"{incomplete} incomplete")
    correct = [r for r in rows if r["correct"]]
    checks.check("at least one evolved program is correct", bool(correct), f"{len(correct)}/{len(rows)} correct")
    evaluations = Counter(r["evaluation"] for r in rows)
    logger.info(f"Evaluation outcomes: {dict(evaluations)}")
    if correct and initial_score is not None:
        logger.info(f"Best score {max(r['score'] for r in correct):.4f} (initial program: {initial_score:.4f})")
    checks.finish()


if __name__ == "__main__":
    try:
        main()
    except Exception:
        logger.error("Component test crashed:\n" + traceback.format_exc())
        sys.exit(EXIT_FAILED)
