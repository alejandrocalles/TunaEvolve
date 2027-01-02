from __future__ import annotations
import json
import shutil
import uuid
import time
import logging
import yaml
from rich.logging import RichHandler
from rich.table import Table
from rich.console import Console
import rich.box
from typing import List, Optional, Union, cast, Dict, Tuple, Any
from datetime import datetime
from pathlib import Path
from dataclasses import dataclass, field, asdict
from subprocess import Popen
import asyncio
import math
from shinka.launch import JobScheduler, JobConfig, ProcessWithLogging
from shinka.database import ProgramDatabase, DatabaseConfig, Program
from shinka.database.snapshots import DatabaseSnapshots
from shinka.database.evaluation import (
    EVALUATION_METADATA_KEY,
    EvaluationOutcome,
    classify_evaluation,
)
from shinka.llm import (
    LLMClient,
    extract_between,
    AsyncLLMClient,
    AsyncClientConfig,
    EmbeddingClient,
    BanditBase,
    AsymmetricUCB,
    QueryResult
)
from shinka.edit import (
    apply_diff_patch,
    apply_full_patch,
    summarize_diff,
    redact_immutable,
)
from shinka.core.sampler import PromptSampler
from shinka.core.summarizer import MetaSummarizer
from shinka.core.novelty_judge import NoveltyJudge, AsyncNoveltyJudge
from shinka.core.run_safety import (
    FINGERPRINT_METADATA_KEY,
    STOP_FILES,
    CostLedger,
    RunFingerprintMismatch,
    cost_of_programs,
    dump_fingerprint,
    failed_generations_streak,
    fingerprint_differences,
    normalize_fingerprint,
    replace_with_copy,
    stop_record,
    write_json_record,
)
from shinka.logo import print_gradient_logo
from shinka.core.task_hooks import PostEvaluationHook, run_post_evaluation_hook
from shinka.core.provenance import MODEL_CHECKPOINT_METADATA_KEY, record_launch
from shinka.llm.client import is_local_vllm_model

FOLDER_PREFIX = "gen"


def program_dirname(generation: int, branch_id: int, num_branches_per_generation: int) -> str:
    """The name of the folder of a program of `TunaEvolutionRunner`.

    The branch id is zero-padded to the width of the largest one. Generation 0
    has a single folder, `gen_0_branch_0` (see `_run_generation_0`).
    """
    if generation == 0:
        return f"{FOLDER_PREFIX}_0_branch_0"
    num_digits = math.ceil(math.log(num_branches_per_generation, 10))
    return f"{FOLDER_PREFIX}_{generation}_branch_{branch_id:0{num_digits}d}"


def classify_job_results(
    scheduler: JobScheduler, results: Optional[Dict[str, Any]], rtime: float
) -> EvaluationOutcome:
    """Classifies the results of an evaluation job (see
    `shinka.database.evaluation`) and logs why a program got no score."""
    outcome = classify_evaluation(results, rtime, scheduler.time_limit_seconds)
    if not outcome.correct:
        logger.info(f"Evaluation without score ({outcome.status}): {outcome.error}")
    return outcome


@dataclass
class EvolutionConfig:
    task_sys_msg: Optional[str] = None
    patch_types: List[str] = field(default_factory=lambda: ["diff"])
    patch_type_probs: List[float] = field(default_factory=lambda: [1.0])
    num_generations: int = 10
    max_parallel_jobs: int = 2
    max_patch_resamples: int = 3
    max_patch_attempts: int = 5
    job_type: str = "local"
    language: str = "python"
    llm_models: List[str] = field(default_factory=lambda: ["azure-gpt-4.1-mini"])
    llm_dynamic_selection: Optional[Union[str, BanditBase]] = None
    llm_dynamic_selection_kwargs: dict = field(default_factory=lambda: {})
    llm_kwargs: dict = field(default_factory=lambda: {})
    meta_rec_interval: Optional[int] = None
    meta_llm_models: Optional[List[str]] = None
    meta_llm_kwargs: dict = field(default_factory=lambda: {})
    meta_max_recommendations: int = 5
    embedding_model: Optional[str] = None
    init_program_path: Optional[str] = "initial.py"
    results_dir: Optional[str] = None
    max_novelty_attempts: int = 3
    code_embed_sim_threshold: float = 1.0
    novelty_llm_models: Optional[List[str]] = None
    novelty_llm_kwargs: dict = field(default_factory=lambda: {})
    use_text_feedback: bool = False
    num_branches_per_generation: int = 6
    async_llm_client_config: Optional[AsyncClientConfig] = None
    novelty_async_llm_client_config: Optional[AsyncClientConfig] = None

    # Run safety (`shinka.core.run_safety`), all off by default and only
    # supported by `TunaEvolutionRunner`.
    # Stop starting new generations once the estimated API cost of the run
    # (kept across restarts) reaches this amount; generations already started
    # finish.
    max_api_cost: Optional[float] = None
    # Stop after this many completed generations in a row without a correct
    # program (counted since the process started).
    max_failed_generations: Optional[int] = None
    # What defines the scores of the run (objective, target, evaluation
    # budget...), declared by the task config. It is stamped into the
    # database, and a run is not resumed under a different one...
    run_fingerprint: Optional[Dict[str, Any]] = None
    # ...unless this is set.
    allow_fingerprint_mismatch: bool = False
    # Copy the code into `launches/<NNN>/code/` of the results directory at
    # each launch (`shinka.core.provenance`). Without git, it is always copied.
    copy_source_code: bool = False

    def __post_init__(self) -> None:
        if self.max_api_cost is not None and not self.max_api_cost > 0:
            raise ValueError(f"max_api_cost must be positive, got {self.max_api_cost}")
        if self.max_failed_generations is not None and self.max_failed_generations < 1:
            raise ValueError(
                f"max_failed_generations must be at least 1, got {self.max_failed_generations}"
            )
        # Hydra passes the mapping as an OmegaConf container
        self.run_fingerprint = normalize_fingerprint(self.run_fingerprint)


@dataclass
class RunningJob:
    """Represents a running job in the queue."""

    job_id: Union[str, Popen, ProcessWithLogging]
    exec_fname: str
    results_dir: str
    start_time: float
    generation: int
    parent_id: Optional[str]
    archive_insp_ids: List[str]
    top_k_insp_ids: List[str]
    code_diff: Optional[str]
    meta_patch_data: Optional[dict]
    code_embedding: List[float] = field(default_factory=list)
    embed_cost: float = 0.0
    novelty_cost: float = 0.0
    branch_id: int = 0


# Set up logging
logger = logging.getLogger(__name__)

class VerboseAdapter(logging.LoggerAdapter):
    """
    A logger adapter that discards the message if the `verbose` flag
    is set to false.

    Usage example:
    ```python
    class A:
        def __init__(self, verbose=True):
            logger = logging.getLogger(__name__)
            self.logger = VerboseAdapter(logger, dict(verbose=verbose))
            self.logger.info(...)
            self.logger.error(...)
    ```
    """

    def log(self, level, msg, *args, **kwargs):
        if self.extra is None or self.extra.get('verbose'):
            super().log(level, msg, *args, **kwargs)

class ReadableSemaphore(asyncio.Semaphore):
    """A semaphore that exposes its number of waiters."""
    @property
    def waiting_count(self) -> int:
        return len(self._waiters) if self._waiters else 0

class PatchJob:
    """
    Holds the data related to an LLM patch generation job,
    as opposed to `RunningJob`, which holds the data
    related to an evaluation job.

    A 'patch' is a valid mutation of the parent program generated by an LLM.
    - For a 'full' patch, the LLM is asked to generate the entire evolved block.
    - For a 'diff' patch, the LLM is asked to generate targeted
    modifications to the evolved block in a 'diff' format.
    """

    class PatchError(Exception):
        """
        Internal class to represent errors specific to this job.
        """
        
        def __init__(self, message: str):
            super().__init__(message)

    def __init__(
        self,
        runner: TunaEvolutionRunner,
        current_gen: int,
        branch_id: int,
        parent_program: Optional[Program],
        archive_programs: List[Program],
        top_k_programs: List[Program],
        system_msg: str,
        user_msg: str,
        patch_type: Optional[str],
        meta_recommendations: Tuple[Optional[str], Optional[str], Optional[str]],
    ):
        """
        Initializes this patch job.

        :param runner: the evolution runner
        :type runner: TunaEvolutionRunner
        :param current_gen: the current generation
        :type current_gen: int
        :param branch_id: int
        """
        if current_gen > runner.evo_config.num_generations:
            raise ValueError("error: current generation exceeds maximum number of generations")

        self.runner = runner
        self.current_gen = current_gen
        self.branch_id = branch_id

        # Create the output directory
        self._output_path().mkdir(parents=True, exist_ok=True)

        # Initialize prompt information
        self.parent_program = parent_program
        self.archive_programs = archive_programs
        self.top_k_programs = top_k_programs
        self.system_msg = system_msg
        self.user_msg = user_msg
        # the user message is overwritten with error feedback on failed
        # patch attempts, so keep the original to restart the conversation
        self.original_user_msg = user_msg
        self.patch_type = patch_type
        if patch_type is None:
            assert current_gen == 0 and parent_program is None, "only generation 0 is allowed to have no patch type"
        elif patch_type in ["full", "cross"]:
            self.apply_patch = apply_full_patch
        elif patch_type == "diff":
            self.apply_patch = apply_diff_patch
        elif patch_type == "paper":
            raise NotImplementedError("Paper edit not implemented.")
            # self.apply_patch = apply_paper_patch
        else:
            raise ValueError(f"Invalid patch type: {patch_type}")
        self.msg_history: List[Dict] = []

        self.max_patch_attempts = runner.evo_config.max_patch_attempts
        self.llm_kwargs: Dict = runner.llm.get_kwargs()

        # Initialize outputs
        self.code_diff: Optional[str] = None
        self.api_cost: float = 0
        self.embed_cost: float = 0
        self.code_embedding: List[float] = []
        self.novelty_cost: float = 0
        self.num_novelty_checks: int = 0
        self.novelty_explanation: str = ""

        # Initialize metadata
        self.meta_patch_data: Dict[Any, Any] = {}
        # The weights that write the program, if the local model does. The
        # model of a job is chosen once, here, and the served checkpoint only
        # changes between two calls to `run`, once every job has finished.
        checkpoint = getattr(runner, "model_checkpoint", None)
        if checkpoint is not None and is_local_vllm_model(self.llm_kwargs.get("model_name", "")):
            self.meta_patch_data[MODEL_CHECKPOINT_METADATA_KEY] = dict(checkpoint)
        meta_recs, meta_summary, meta_scratch = meta_recommendations
        # Add meta-recommendations/summary/scratchpad to meta_patch_data
        if meta_recs is not None:
            self.meta_patch_data["meta_recommendations"] = meta_recs
            self.meta_patch_data["meta_summary"] = meta_summary
            self.meta_patch_data["meta_scratch_pad"] = meta_scratch

    async def run(self) -> None:
        """Run this patch job.

        Iterate over novelty attempts to generate a patch
        and submit to the runner's job queue.
        """
        if self.current_gen == 0:
            # no patch can be generated without a parent -> submit directly
            self._submit_as_running_job()
            return

        assert self.parent_program is not None and self.patch_type is not None, "expected this job to have a parent program and a patch type"

        # should acquire the runner's semaphore before running
        async with self.runner.semaphore:
            # Loop over novelty attempts
            for novelty_attempt_index in range(self.runner.evo_config.max_novelty_attempts):
                # Generate patch
                await self._generate_patch(novelty_attempt_index=novelty_attempt_index)
                if await self._accept_patch_novelty():
                    # If the patch is accepted, break out of novelty attempts
                    break

        # Add novelty check information to meta_patch_data if any checks were performed
        if self.num_novelty_checks > 0:
            self.meta_patch_data["novelty_checks_performed"] = self.num_novelty_checks
            self.meta_patch_data["novelty_cost"] = self.novelty_cost
            self.meta_patch_data["novelty_explanation"] = self.novelty_explanation
        
        self._submit_as_running_job()

    async def _generate_patch(self, novelty_attempt_index: int) -> None:
        """
        Generates a valid patch for the parent program with retries.
        Note: this function will reset most entries of `self.meta_patch_data`
        to overwrite data from previous novelty attempts.

        :param novelty_attempt: the index of the novelty attempt
        :type novelty_attempt: int
        """

        assert self.parent_program is not None and self.current_gen != 0, "expected this job to have a parent program"

        # Start a new conversation from the original prompt, discarding
        # the error feedback of the previous novelty attempt
        self.user_msg = self.original_user_msg
        self.msg_history = []

        # Notify the selection algorithm of the model being used
        if self.runner.llm_selection is not None:
            model_name = self.llm_kwargs["model_name"]
            self.runner.llm_selection.update_submitted(model_name)

        # Reset metadata
        self.meta_patch_data |= {
            "patch_type": self.patch_type,
            "api_costs": self.api_cost,
            "num_applied": 0,
            "patch_name": None,
            "patch_description": None,
            "error_attempt": "Max attempts reached without sucessful patch.", # Default error
            "novelty_attempt": novelty_attempt_index,
            "resample_attempt": None, # FIXME set value to 1 if it breaks
            "patch_attempt": 0,
            **self.llm_kwargs,
            "llm_result": None,
            "diff_summary": {},
            # status of the first reply in the conversation stored in
            # llm_result, i.e. the reply to the original prompt:
            # "valid_patch", "invalid_patch", or None if no reply was
            # stored (see `_record_first_reply_status`)
            "first_reply_status": None,
        }

        # Try to generate and apply patches with retries
        for patch_attempt_idx in range(self.max_patch_attempts):
            try:
                self.runner.logger.info(
                    f"STARTING PATCH ATTEMPT {patch_attempt_idx + 1}/{self.runner.evo_config.max_patch_attempts} "
                    f"Gen {self.current_gen} Branch {self.branch_id} - patch type {self.patch_type}"
                )
                llm_response = await self._try_generate_patch(patch_attempt_index=patch_attempt_idx)
                self.meta_patch_data['llm_result'] = llm_response.to_dict()
                self._try_parse_and_apply_patch(
                    llm_response=llm_response,
                    patch_attempt_index=patch_attempt_idx
                )
                break # Break from patch attempts
            except PatchJob.PatchError as error:
                self.meta_patch_data["error_attempt"] = str(error)

        # Every query is paid for, failed attempts included: without this, a
        # job whose attempts all failed would record none of their cost
        self.meta_patch_data["api_costs"] = self.api_cost

        if self.runner.verbose and self.meta_patch_data["num_applied"] > 0:
            self.runner._print_metadata_table(self.meta_patch_data, self.current_gen, self.branch_id)

    async def _try_generate_patch(self, patch_attempt_index: int) -> QueryResult:
        """
        Tries to generate a patch, raising a `PatchError` with an appropriate message if the attempt fails.
        
        :param patch_attempt_index: the index of this attempt
        :type patch_attempt_index: int
        :return llm_response: the result of the patch generation query if the query succeeds
        :rtype: QueryResult
        :raises PatchJob.PatchError: if the query to the LLM fails or results in an empty or incomplete response
        """

        assert self.parent_program is not None and self.current_gen != 0, "expected this job to have a parent program"

        max_patch_attempts = self.runner.evo_config.max_patch_attempts
        llm_response = await self.runner.llm.query(
            msg=self.user_msg,
            system_msg=self.system_msg,
            msg_history=self.msg_history,
            llm_kwargs=self.llm_kwargs,
        )

        if llm_response is not None and llm_response.cost:
            self.api_cost += llm_response.cost
            self.runner.cost_ledger.charge("api", llm_response.cost)

        failure_str = f"  PATCH ATTEMPT {patch_attempt_index + 1}/{max_patch_attempts} FAILURE. "

        if llm_response is None or not llm_response.content or llm_response.incomplete_reason is not None:
            # No usable reply: the query failed, the reply is empty, or it was
            # cut off (e.g. by the output token limit). A partial reply cannot
            # be parsed, and feeding it back would not give the model a larger
            # output budget, so the prompt and the message history are left
            # unchanged and the next patch attempt resends the same query.
            # Each such reply consumes one of the `max_patch_attempts`
            # attempts of the loop in `_generate_patch`, so repeated unusable
            # replies cannot cause an infinite loop.
            if llm_response is None:
                error = "LLM query failed."
            elif llm_response.incomplete_reason is not None:
                error = f"LLM response was incomplete ({llm_response.incomplete_reason})."
            else:
                error = "LLM response content was empty."
            self.runner.logger.info(failure_str + f"Error: {error}")
            raise PatchJob.PatchError(error)

        return llm_response

    def _record_first_reply_status(self, llm_response: QueryResult, status: str) -> None:
        """
        Records the status of the reply if it is the first reply stored in the
        conversation of this novelty attempt, i.e. the reply to the original prompt.
        Failed queries and empty or incomplete replies are never stored,
        so they are not recorded.

        :param status: "valid_patch" or "invalid_patch"
        """
        if len(llm_response.new_msg_history) <= 2:
            self.meta_patch_data["first_reply_status"] = status

    def _try_parse_and_apply_patch(self, llm_response: QueryResult, patch_attempt_index: int) -> None:
        """
        Tries to parse a patch from an LLM response and apply it to the
        parent program, raising a `PatchError` with an appropriate
        error message if the attempt fails.
        
        :param llm_response: the response of the LLM, as returned by `self._try_generate_patch`
        :type llm_response: QueryResult
        :param patch_attempt_index: the index of this patch attempt
        :type patch_attempt_index: int
        :raises PatchJob.PatchError: if the attempt fails
        """

        assert self.parent_program is not None and self.current_gen != 0, "expected this job to have a parent program"

        patch_name = extract_between(
            llm_response.content,
            "<NAME>",
            "</NAME>",
            False,
        )
        patch_description = extract_between(
            llm_response.content,
            "<DESCRIPTION>",
            "</DESCRIPTION>",
            False,
        )

        # Apply the code patch (diff/full rewrite)
        (
            _,
            num_applied_attempt,
            output_path_attempt,
            error_message,
            patch_txt_attempt,
            patch_path,
        ) = self.apply_patch(
            original_str=self.parent_program.code,
            patch_str=llm_response.content,
            patch_dir=self._output_path(),
            language=self.runner.evo_config.language,
            verbose=False,
        )

        # Handle any errors
        if error_message is not None or num_applied_attempt == 0:
            error_str = error_message or "No changes applied."
            self._record_first_reply_status(llm_response, "invalid_patch")

            # Set prompt information for next attempt
            self.user_msg = (
                "The previous edit was not successful."
                + " This was the error message: \n\n"
                + error_str
                + "\n\n Try again."
            )
            self.msg_history = llm_response.new_msg_history

            self.runner.logger.info(
                f"  PATCH ATTEMPT {patch_attempt_index + 1}/{self.max_patch_attempts} FAILURE "
                f"Gen {self.current_gen} Branch {self.branch_id} - "
                f"Error: '{error_str}', "
                f"Patches Applied: {num_applied_attempt}."
            )
            raise PatchJob.PatchError(error_str)

        self._record_first_reply_status(llm_response, "valid_patch")
        diff_summary = summarize_diff(str(patch_path)) if patch_path else {}
        self.runner.logger.info(
            f"  PATCH ATTEMPT {patch_attempt_index + 1}/{self.max_patch_attempts} SUCCESS. "
            f"Output: {output_path_attempt}, "
            f"Patches Applied: {num_applied_attempt}."
        )

        # Only consider the diff summary for the original source file
        original_filename = f"original.{self.runner.lang_ext}"
        if original_filename in diff_summary:
            diff_summary = diff_summary[original_filename]

        # Update the relevant fields of the metadata
        self.meta_patch_data |= {
            "api_costs": self.api_cost,
            "num_applied": num_applied_attempt,
            "error_attempt": None,
            "patch_name": patch_name,
            "patch_description": patch_description,
            "patch_attempt": patch_attempt_index + 1,
            "llm_result": llm_response.to_dict() if llm_response else None,
            "diff_summary": diff_summary,
        }

        # Update the code_diff
        self.code_diff = patch_txt_attempt

    async def _accept_patch_novelty(self) -> bool:
        """
        Determines whether the latest generated patch is novel enough.
        Should only be called after `self._generate_patch`.

        :return should_accept: `True` if the program should be accepted, `False` otherwise.
        """

        assert self.parent_program is not None and self.current_gen != 0, "expected this job to have a parent program"

        # Get the code embedding for the evaluated code
        code_embedding, embedding_cost = self.runner.get_code_embedding(self._exec_filename())
        self.code_embedding = code_embedding
        self.embed_cost += embedding_cost

        if not code_embedding:
            self.runner.novelty_judge.log_novelty_skip_message("no embedding")
            # Accept programs with no code embedding
            return True

        novelty_judge = self.runner.novelty_judge
        if not novelty_judge.should_check_novelty(code_embedding, self.current_gen, self.parent_program, self.runner.db):
            island_manager = self.runner.db.island_manager
            if not island_manager or not hasattr(island_manager, "are_all_islands_initialized"):
                novelty_judge.log_novelty_skip_message("no island manager")
            elif not island_manager.are_all_islands_initialized():
                novelty_judge.log_novelty_skip_message("not all islands initialized yet")
            # Accept programs that shouldn't have their novelty checked
            return True

        # Otherwise check the novelty
        should_accept, novelty_metadata = await novelty_judge.assess_novelty_with_rejection_sampling(
            self._exec_filename(), code_embedding, self.parent_program, self.runner.db
        )

        # Update costs and metadata from novelty assessment
        novelty_cost = novelty_metadata.get("novelty_total_cost", 0.0)
        self.novelty_cost += novelty_cost
        self.runner.cost_ledger.charge("novelty", novelty_cost)
        self.num_novelty_checks = novelty_metadata.get("novelty_checks_performed", 0)
        self.novelty_explanation = novelty_metadata.get("novelty_explanation", "")

        return should_accept

    def _submit_as_running_job(self) -> None:
        """
        Submits this job as a `RunningJob` in the runner's job queue.
        """

        # Add to running jobs queue
        job_id = self.runner.scheduler.submit_async(self._exec_filename(), self._results_dirname())

        # Add to running jobs queue
        running_job = RunningJob(
            job_id=job_id,
            exec_fname=self._exec_filename(),
            results_dir=self._results_dirname(),
            start_time=time.time(),
            generation=self.current_gen,
            branch_id=self.branch_id,
            parent_id=self.parent_program.id if self.parent_program else None,
            archive_insp_ids=[p.id for p in self.archive_programs],
            top_k_insp_ids=[p.id for p in self.top_k_programs],
            code_diff=self.code_diff,
            meta_patch_data=self.meta_patch_data,
            code_embedding=self.code_embedding,
            embed_cost=self.embed_cost,
            novelty_cost=self.novelty_cost,
        )

        self.runner.running_jobs.append(running_job)

        self.runner.logger.info(
            f"Submitted job for Gen {self.current_gen} Branch {self.branch_id}, "
            f"queue size: {len(self.runner.running_jobs)}"
        )

    def _output_path(self) -> Path:
        return Path(self.runner.results_dir).joinpath(
            program_dirname(
                self.current_gen,
                self.branch_id,
                self.runner.evo_config.num_branches_per_generation,
            )
        )

    def _results_path(self) -> Path:
        return self._output_path().joinpath("results")

    def _results_dirname(self) -> str:
        return str(self._results_path())

    def _exec_filepath(self) -> Path:
        return self._output_path().joinpath(f"main.{self.runner.lang_ext}")

    def _exec_filename(self) -> str:
        return str(self._exec_filepath())

class EvolutionRunner:
    def __init__(
        self,
        evo_config: EvolutionConfig,
        job_config: JobConfig,
        db_config: DatabaseConfig,
        verbose: bool = True,
        post_evaluation_hook: Optional[PostEvaluationHook] = None,
        run_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            post_evaluation_hook: Called after each evaluated program is added
                to the database (see `shinka.core.task_hooks`).
            run_config: The resolved configuration of the launch, as plain
                data, recorded with the launch (see `shinka.core.provenance`).
        """
        self.evo_config = evo_config
        self.job_config = job_config
        self.db_config = db_config
        self.verbose = verbose
        self.post_evaluation_hook = post_evaluation_hook
        self.run_config = run_config

        print_gradient_logo((255, 0, 0), (255, 255, 255))
        if evo_config.results_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.results_dir = f"results_{timestamp}"
        else:
            self.results_dir = Path(evo_config.results_dir)

        if self.verbose:
            # Create log file path in results directory
            log_filename = f"{self.results_dir}/evolution_run.log"
            Path(self.results_dir).mkdir(parents=True, exist_ok=True)

            # Set up logging with both console and file handlers
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                handlers=[
                    RichHandler(
                        show_time=False, show_level=False, show_path=False
                    ),  # Console output (clean)
                    logging.FileHandler(
                        log_filename, mode="a", encoding="utf-8"
                    ),  # File output (detailed)
                ],
            )

            # Also log the initial setup information
            logger.info("=" * 80)
            start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"Evolution run started at {start_time}")
            logger.info(f"Results directory: {self.results_dir}")
            logger.info(f"Log file: {log_filename}")
            logger.info("=" * 80)

        unsupported = [
            name
            for name, value in [
                ("max_api_cost", evo_config.max_api_cost),
                ("max_failed_generations", evo_config.max_failed_generations),
            ]
            if value is not None
        ]
        if unsupported:
            logger.warning(
                f"EvolutionRunner ignores {', '.join(unsupported)}: "
                "only TunaEvolutionRunner supports the run safeguards."
            )
        if evo_config.run_fingerprint is not None:
            # declared by the task, not chosen for this run: no warning
            logger.info(
                "EvolutionRunner doesn't check the task's run_fingerprint "
                "on resume: only TunaEvolutionRunner does."
            )

        # Check if we are resuming a run
        resuming_run = False
        db_path = Path(f"{self.results_dir}/{db_config.db_path}")
        if self.evo_config.results_dir is not None and db_path.exists():
            resuming_run = True

        # Initialize LLM selection strategy
        if evo_config.llm_dynamic_selection is None:
            self.llm_selection = None
        elif isinstance(evo_config.llm_dynamic_selection, BanditBase):
            self.llm_selection = evo_config.llm_dynamic_selection
        elif (evo_config.llm_dynamic_selection.lower() == "ucb") or (
            evo_config.llm_dynamic_selection.lower() == "ucb1"
        ):
            self.llm_selection = AsymmetricUCB(
                arm_names=evo_config.llm_models,
                **evo_config.llm_dynamic_selection_kwargs,
            )
        else:
            raise ValueError("Invalid llm_dynamic_selection")

        # Initialize database and scheduler
        db_config.db_path = str(db_path)
        embedding_model_to_use = (
            evo_config.embedding_model or "text-embedding-3-small"
        )
        self.db = ProgramDatabase(
            config=db_config, embedding_model=embedding_model_to_use
        )
        # Copies of the database for `tuna_status` and `tuna_export`
        self.snapshots = DatabaseSnapshots.from_config(db_config, self.results_dir)
        self.scheduler = JobScheduler(
            job_type=evo_config.job_type,
            config=job_config,  # type: ignore
            verbose=verbose,
        )

        self.llm = LLMClient(
            model_names=evo_config.llm_models,
            model_selection=self.llm_selection,
            **evo_config.llm_kwargs,
            verbose=verbose,
        )
        if evo_config.embedding_model is not None:
            self.embedding = EmbeddingClient(
                model_name=evo_config.embedding_model,
                verbose=verbose,
            )
        else:
            self.embedding = None

        if evo_config.meta_llm_models is not None:
            self.meta_llm = LLMClient(
                model_names=evo_config.meta_llm_models,
                **evo_config.meta_llm_kwargs,
                verbose=verbose,
            )
        else:
            self.meta_llm = None

        if evo_config.novelty_llm_models is not None:
            self.novelty_llm = LLMClient(
                model_names=evo_config.novelty_llm_models,
                **evo_config.novelty_llm_kwargs,
                verbose=verbose,
            )
        else:
            self.novelty_llm = None

        # Initialize PromptSampler for handling LLM code prompts
        self.prompt_sampler = PromptSampler(
            task_sys_msg=evo_config.task_sys_msg,
            language=evo_config.language,
            patch_types=evo_config.patch_types,
            patch_type_probs=evo_config.patch_type_probs,
            use_text_feedback=evo_config.use_text_feedback,
        )

        # Initialize MetaSummarizer for meta-recommendations
        self.meta_summarizer = MetaSummarizer(
            meta_llm_client=self.meta_llm,
            language=evo_config.language,
            use_text_feedback=evo_config.use_text_feedback,
            max_recommendations=evo_config.meta_max_recommendations,
        )

        # Initialize NoveltyJudge for novelty assessment
        self.novelty_judge = NoveltyJudge(
            novelty_llm_client=self.novelty_llm,
            language=evo_config.language,
            similarity_threshold=evo_config.code_embed_sim_threshold,
            max_novelty_attempts=evo_config.max_novelty_attempts,
        )

        # Initialize rich console for formatted output
        self.console = Console()

        if self.evo_config.language == "cuda":
            self.lang_ext = "cu"
        elif self.evo_config.language == "cpp":
            self.lang_ext = "cpp"
        elif self.evo_config.language == "python":
            self.lang_ext = "py"
        elif self.evo_config.language == "rust":
            self.lang_ext = "rs"
        elif self.evo_config.language == "swift":
            self.lang_ext = "swift"
        elif self.evo_config.language in ["json", "json5"]:
            self.lang_ext = "json"
        else:
            msg = f"Language {self.evo_config.language} not supported"
            raise ValueError(msg)

        # Queue for managing parallel jobs
        self.running_jobs: List[RunningJob] = []
        self.best_program_id: Optional[str] = None
        self.next_generation_to_submit = 0

        if resuming_run:
            self.completed_generations = self.db.last_iteration + 1
            self.next_generation_to_submit = self.completed_generations
            logger.info("=" * 80)
            logger.info("RESUMING PREVIOUS EVOLUTION RUN")
            logger.info("=" * 80)
            logger.info(
                f"Resuming evolution from: {self.results_dir}\n"
                f"Found {self.completed_generations} "
                "previously completed generations."
            )
            logger.info("=" * 80)
            self._update_best_solution()
            # Restore meta memory state when resuming
            self._restore_meta_memory()
        else:
            self.completed_generations = 0

        record_launch(
            self.results_dir,
            resumed=resuming_run,
            first_generation=self.completed_generations,
            run_config=run_config,
            run_fingerprint=evo_config.run_fingerprint,
            init_program_path=evo_config.init_program_path,
            eval_program_path=getattr(job_config, "eval_program_path", None),
            copy_source_code=evo_config.copy_source_code,
        )

        # Save experiment configuration to a YAML file
        self._save_experiment_config(evo_config, job_config, db_config)

    def _save_experiment_config(
        self,
        evo_config: EvolutionConfig,
        job_config: JobConfig,
        db_config: DatabaseConfig,
    ) -> None:
        """Save experiment configuration to a YAML file."""
        config_data = {
            "evolution_config": asdict(evo_config),
            "job_config": asdict(job_config),
            "database_config": asdict(db_config),
            "timestamp": datetime.now().isoformat(),
            "results_directory": str(self.results_dir),
        }

        config_path = Path(self.results_dir) / "experiment_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with config_path.open("w", encoding="utf-8") as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)

        logger.info(f"Experiment configuration saved to {config_path}")

    def run(self):
        """Run evolution with parallel job queue."""
        max_jobs = self.evo_config.max_parallel_jobs
        target_gens = self.evo_config.num_generations
        logger.info(
            f"Starting evolution with {max_jobs} parallel jobs, "
            f"target: {target_gens} generations"
        )

        # First, run generation 0 sequentially to populate the database
        if self.completed_generations == 0 and target_gens > 0:
            logger.info("Running generation 0 sequentially to initialize database...")
            self._run_generation_0()
            self.completed_generations = 1
            self.next_generation_to_submit = 1
            logger.info(f"Completed generation 0, total: 1/{target_gens}")

        # Now start parallel execution for remaining generations
        if self.completed_generations < target_gens:
            logger.info("Starting parallel execution for remaining generations...")

            # Main loop: monitor jobs and submit new ones
            while (
                self.completed_generations < target_gens or len(self.running_jobs) > 0
            ):
                # Check for completed jobs
                completed_jobs = self._check_completed_jobs()

                # Process completed jobs
                if completed_jobs:
                    for job in completed_jobs:
                        self._process_completed_job(job)

                    # Update completed generations count
                    self._update_completed_generations()

                    if self.verbose:
                        logger.info(
                            f"Processed {len(completed_jobs)} jobs. "
                            f"Total completed generations: "
                            f"{self.completed_generations}/{target_gens}"
                        )

                self.snapshots.start_if_due()

                # Check if we've completed all generations
                if self.completed_generations >= target_gens:
                    logger.info("All generations completed, exiting...")
                    break

                # Submit new jobs to fill the queue (only if we have capacity)
                if (
                    len(self.running_jobs) < max_jobs
                    and self.next_generation_to_submit < target_gens
                ):
                    self._submit_new_job()

                # Wait a bit before checking again
                time.sleep(2)

            # All jobs are now handled by the main loop above

        # Perform final meta summary for any remaining unprocessed programs
        best_program = self.db.get_best_program()
        self.meta_summarizer.perform_final_summary(str(self.results_dir), best_program)

        # Save final meta memory state
        self._save_meta_memory()

        self.db.print_summary()
        logger.info(f"Evolution completed! {self.completed_generations} generations")
        logger.info("=" * 80)
        end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        logger.info(f"Evolution run ended at {end_time}")
        logger.info("=" * 80)

        self.snapshots.take_final()

    def generate_initial_program(self):
        """Generate initial program with LLM, with retries."""
        llm_kwargs = self.llm.get_kwargs()

        sys_msg, user_msg = self.prompt_sampler.initial_program_prompt()
        msg_history = []
        total_costs = 0.0

        for attempt in range(self.evo_config.max_patch_attempts):
            response = self.llm.query(
                msg=user_msg,
                system_msg=sys_msg,
                llm_kwargs=llm_kwargs,
                msg_history=msg_history,
            )
            if response is None or response.content is None:
                if self.verbose:
                    logger.info(
                        f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                        f"{self.evo_config.max_patch_attempts} "
                        "FAILURE. Error: LLM response content was None."
                    )
                if attempt < self.evo_config.max_patch_attempts - 1:
                    user_msg = (
                        "The previous response was empty. Please try again "
                        "and provide the full code."
                    )
                    if response and response.new_msg_history:
                        msg_history = response.new_msg_history
                    continue
                else:
                    break

            total_costs += response.cost or 0
            initial_code = extract_between(
                response.content,
                f"```{self.evo_config.language}",
                "```",
                False,
            )

            if initial_code:
                patch_name = extract_between(
                    response.content, "<NAME>", "</NAME>", False
                )
                patch_description = extract_between(
                    response.content, "<DESCRIPTION>", "</DESCRIPTION>", False
                )
                if self.evo_config.language == "python":
                    comment_char = "#"
                else:
                    comment_char = "//"

                initial_code = (
                    f"{comment_char} EVOLVE-BLOCK-START\n"
                    f"{initial_code}\n"
                    f"{comment_char} EVOLVE-BLOCK-END\n"
                )

                if self.verbose:
                    logger.info(
                        f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                        f"{self.evo_config.max_patch_attempts} "
                        "SUCCESS."
                    )
                return initial_code, patch_name, patch_description, total_costs
            else:  # code extraction failed
                if self.verbose:
                    logger.info(
                        f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                        f"{self.evo_config.max_patch_attempts} "
                        "FAILURE. Error: Could not extract code from response."
                    )
                if attempt < self.evo_config.max_patch_attempts - 1:
                    user_msg = (
                        "Could not extract code from your last response. "
                        "Please make sure to enclose the code in "
                        "`<CODE>`...`</CODE>` tags."
                    )
                    msg_history = response.new_msg_history
                else:  # last attempt
                    break

        raise ValueError(
            "LLM failed to generate a valid initial program after "
            f"{self.evo_config.max_patch_attempts} attempts."
        )

    def _run_generation_0(self):
        """Setup and run generation 0 to initialize the database."""
        initial_dir = f"{self.results_dir}/{FOLDER_PREFIX}_0"
        Path(initial_dir).mkdir(parents=True, exist_ok=True)
        exec_fname = f"{initial_dir}/main.{self.lang_ext}"
        results_dir = f"{self.results_dir}/{FOLDER_PREFIX}_0/results"
        Path(results_dir).mkdir(parents=True, exist_ok=True)

        api_costs = 0.0
        patch_name = "initial_program"
        patch_description = "Initial program from file."
        patch_type = "init"

        if self.evo_config.init_program_path:
            if self.verbose:
                logger.info(
                    f"Copying initial program from {self.evo_config.init_program_path}"
                )
            shutil.copy(self.evo_config.init_program_path, exec_fname)
        else:
            if self.verbose:
                logger.info(
                    "`init_program_path` not provided, "
                    "generating initial program with LLM..."
                )
            initial_code, patch_name, patch_description, api_costs = (
                self.generate_initial_program()
            )
            with open(exec_fname, "w", encoding="utf-8") as f:
                f.write(initial_code)

            if self.verbose:
                logger.info(f"Initial program generated and saved to {exec_fname}")

        # Run the evaluation synchronously
        results, rtime = self.scheduler.run(exec_fname, results_dir)

        code_embedding, e_cost = self.get_code_embedding(exec_fname)

        # Read the evaluated code for database insertion
        try:
            evaluated_code = Path(exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read code for job {exec_fname}. Error: {e}")
            evaluated_code = ""

        outcome = classify_job_results(self.scheduler, results, rtime)

        # Add the program to the database
        db_program = Program(
            id=str(uuid.uuid4()),
            code=evaluated_code,
            language=self.evo_config.language,
            parent_id=None,
            generation=0,
            archive_inspiration_ids=[],
            top_k_inspiration_ids=[],
            code_diff=None,
            embedding=code_embedding,
            correct=outcome.correct,
            combined_score=outcome.combined_score,
            public_metrics=outcome.public_metrics,
            private_metrics=outcome.private_metrics,
            text_feedback=outcome.text_feedback,
            metadata={
                "compute_time": rtime,
                "api_costs": api_costs,
                "embed_cost": e_cost,
                "novelty_cost": 0.0,  # No novelty cost for generation 0
                "patch_type": patch_type,
                "patch_name": patch_name,
                "patch_description": patch_description,
                "stdout_log": outcome.stdout_log,
                "stderr_log": outcome.stderr_log,
                EVALUATION_METADATA_KEY: outcome.metadata(),
            },
        )

        self.db.add(db_program, verbose=True)
        run_post_evaluation_hook(self.post_evaluation_hook, db_program, results_dir)
        if self.llm_selection is not None:
            if db_program.combined_score is not None:
                self.llm_selection.set_baseline_score(db_program.combined_score)
            else:
                logger.warning(
                    "The initial program has no score, "
                    "the LLM selection keeps its default baseline."
                )
        self.db.save()
        self._update_best_solution()

        # Add the evaluated program to meta memory tracking
        self.meta_summarizer.add_evaluated_program(db_program)

        # Check if we should update meta memory after adding this program
        if self.meta_summarizer.should_update_meta(self.evo_config.meta_rec_interval):
            logger.info(
                f"Updating meta memory after processing "
                f"{len(self.meta_summarizer.evaluated_since_last_meta)} programs..."
            )
            best_program = self.db.get_best_program()
            updated_recs, meta_cost = self.meta_summarizer.update_meta_memory(
                best_program
            )
            if updated_recs:
                # Write meta output file for generation 0
                self.meta_summarizer.write_meta_output(str(self.results_dir))
                # Store meta cost for tracking
                if meta_cost > 0:
                    logger.info(
                        f"Meta recommendation generation cost: ${meta_cost:.4f}"
                    )
                    # Add meta cost to this program's metadata (the one that triggered the update)
                    if db_program.metadata is None:
                        db_program.metadata = {}
                    db_program.metadata["meta_cost"] = meta_cost
                    # Update the program in the database with the new metadata
                    import json

                    metadata_json = json.dumps(db_program.metadata)
                    self.db.cursor.execute(
                        "UPDATE programs SET metadata = ? WHERE id = ?",
                        (metadata_json, db_program.id),
                    )
                    self.db.conn.commit()

        # Save meta memory state after each job completion
        self._save_meta_memory()

    def _update_completed_generations(self):
        """
        Update the count of completed generations from the database.
        A generation `g` is considered complete if all generations from 0..g
        have at least one program in the database. This ensures the count
        advances sequentially without gaps.
        """
        last_gen = self.db.last_iteration
        if last_gen == -1:
            self.completed_generations = 0
            return

        # Check for contiguous generations from 0 up to last_gen
        completed_up_to = 0
        for i in range(last_gen + 1):
            if self.db.get_programs_by_generation(i):
                completed_up_to = i + 1
            else:
                # Found a gap, so contiguous sequence is broken
                self.completed_generations = completed_up_to
                return

        self.completed_generations = completed_up_to

    def _submit_new_job(self):
        """Submit a new job to the queue."""
        current_gen = self.next_generation_to_submit

        if current_gen >= self.evo_config.num_generations:
            return

        self.next_generation_to_submit += 1

        exec_fname = (
            f"{self.results_dir}/{FOLDER_PREFIX}_{current_gen}/main.{self.lang_ext}"
        )
        results_dir = f"{self.results_dir}/{FOLDER_PREFIX}_{current_gen}/results"
        Path(results_dir).mkdir(parents=True, exist_ok=True)

        # Get current meta-recommendations for this job
        meta_recs, meta_summary, meta_scratch = self.meta_summarizer.get_current()

        # Sample parent and inspiration programs
        if current_gen == 0:
            parent_id = None
            archive_insp_ids = []
            top_k_insp_ids = []
            code_diff = None
            meta_patch_data = {}
            # Initial program already copied in setup_initial_program
        else:
            api_costs = 0
            embed_cost = 0
            novelty_cost = 0.0
            novelty_checks_performed = 0
            # Loop over novelty attempts
            for nov_attempt in range(self.evo_config.max_novelty_attempts):
                # Loop over patch resamples - including parents
                for resample in range(self.evo_config.max_patch_resamples):
                    (
                        parent_program,
                        archive_programs,
                        top_k_programs,
                    ) = self.db.sample(
                        target_generation=current_gen,
                        novelty_attempt=nov_attempt + 1,
                        max_novelty_attempts=self.evo_config.max_novelty_attempts,
                        resample_attempt=resample + 1,
                        max_resample_attempts=self.evo_config.max_patch_resamples,
                    )
                    archive_insp_ids = [p.id for p in archive_programs]
                    top_k_insp_ids = [p.id for p in top_k_programs]
                    parent_id = parent_program.id
                    # Run patch (until success with max attempts)
                    code_diff, meta_patch_data, num_applied_attempt = self.run_patch(
                        parent_program,
                        archive_programs,
                        top_k_programs,
                        current_gen,
                        novelty_attempt=nov_attempt + 1,
                        resample_attempt=resample + 1,
                    )
                    api_costs += meta_patch_data["api_costs"]
                    if (
                        meta_patch_data["error_attempt"] is None
                        and num_applied_attempt > 0
                    ):
                        meta_patch_data["api_costs"] = api_costs
                        break

                # Get the code embedding for the evaluated code
                code_embedding, e_cost = self.get_code_embedding(exec_fname)
                embed_cost += e_cost

                if not code_embedding:
                    self.novelty_judge.log_novelty_skip_message("no embedding")
                    break

                # Use NoveltyJudge for novelty assessment with rejection sampling
                if self.novelty_judge.should_check_novelty(
                    code_embedding, current_gen, parent_program, self.db
                ):
                    should_accept, novelty_metadata = (
                        self.novelty_judge.assess_novelty_with_rejection_sampling(
                            exec_fname, code_embedding, parent_program, self.db
                        )
                    )

                    # Update costs and metadata from novelty assessment
                    novelty_cost += novelty_metadata.get("novelty_total_cost", 0.0)
                    novelty_checks_performed = novelty_metadata.get(
                        "novelty_checks_performed", 0
                    )
                    novelty_explanation = novelty_metadata.get(
                        "novelty_explanation", ""
                    )

                    if should_accept:
                        break
                    # If not accepted, continue to next attempt (rejection sampling)
                else:
                    if not self.db.island_manager or not hasattr(
                        self.db.island_manager, "are_all_islands_initialized"
                    ):
                        self.novelty_judge.log_novelty_skip_message("no island manager")
                    elif not self.db.island_manager.are_all_islands_initialized():
                        self.novelty_judge.log_novelty_skip_message(
                            "not all islands initialized yet"
                        )
                    break

        # Add meta-recommendations/summary/scratchpad to meta_patch_data
        if meta_recs is not None:
            meta_patch_data["meta_recommendations"] = meta_recs
            meta_patch_data["meta_summary"] = meta_summary
            meta_patch_data["meta_scratch_pad"] = meta_scratch

        # Add novelty check information to meta_patch_data if any checks were performed
        if current_gen > 0 and novelty_checks_performed > 0:
            meta_patch_data["novelty_checks_performed"] = novelty_checks_performed
            meta_patch_data["novelty_cost"] = novelty_cost
            meta_patch_data["novelty_explanation"] = novelty_explanation

        # Submit the job asynchronously
        job_id = self.scheduler.submit_async(exec_fname, results_dir)

        # Add to running jobs queue
        running_job = RunningJob(
            job_id=job_id,
            exec_fname=exec_fname,
            results_dir=results_dir,
            start_time=time.time(),
            generation=current_gen,
            parent_id=parent_id,
            archive_insp_ids=archive_insp_ids,
            top_k_insp_ids=top_k_insp_ids,
            code_diff=code_diff,
            meta_patch_data=meta_patch_data,
            code_embedding=code_embedding,
            embed_cost=embed_cost,
            novelty_cost=novelty_cost,
        )
        self.running_jobs.append(running_job)

        if self.verbose:
            logger.info(
                f"Submitted job for generation {current_gen}, "
                f"queue size: {len(self.running_jobs)}"
            )

    def _check_completed_jobs(self) -> List[RunningJob]:
        """Check for completed jobs and return them."""
        completed = []
        still_running = []

        for job in self.running_jobs:
            is_running = self.scheduler.check_job_status(job)
            if not is_running:
                # Job completed
                if self.verbose:
                    logger.info(f"Job {job.job_id} completed!")
                completed.append(job)
            else:
                # Job still running
                still_running.append(job)

        self.running_jobs = still_running
        return completed

    def _process_completed_job(self, job: RunningJob):
        """Process a completed job and add results to database."""
        end_time = time.time()
        rtime = end_time - job.start_time

        # Get job results
        results = self.scheduler.get_job_results(job.job_id, job.results_dir)

        # Read the evaluated code
        try:
            evaluated_code = Path(job.exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read code for job {job.job_id}. Error: {e}")
            evaluated_code = ""

        # Use pre-computed embedding and novelty costs
        code_embedding = job.code_embedding
        e_cost = job.embed_cost
        n_cost = job.novelty_cost
        if self.verbose:
            logger.debug(
                f"=> Using pre-computed embedding for job {job.job_id}, "
                f"embed cost: {e_cost:.4f}, novelty cost: {n_cost:.4f}"
            )

        outcome = classify_job_results(self.scheduler, results, rtime)

        # Add the program to the database
        db_program = Program(
            id=str(uuid.uuid4()),
            code=evaluated_code,
            language=self.evo_config.language,
            parent_id=job.parent_id,
            generation=job.generation,
            archive_inspiration_ids=job.archive_insp_ids,
            top_k_inspiration_ids=job.top_k_insp_ids,
            code_diff=job.code_diff,
            embedding=code_embedding,
            correct=outcome.correct,
            combined_score=outcome.combined_score,
            public_metrics=outcome.public_metrics,
            private_metrics=outcome.private_metrics,
            text_feedback=outcome.text_feedback,
            metadata={
                "compute_time": rtime,
                **(job.meta_patch_data or {}),
                "embed_cost": e_cost,
                "novelty_cost": n_cost,
                "stdout_log": outcome.stdout_log,
                "stderr_log": outcome.stderr_log,
                EVALUATION_METADATA_KEY: outcome.metadata(),
            },
        )
        self.db.add(db_program, verbose=True)
        run_post_evaluation_hook(self.post_evaluation_hook, db_program, job.results_dir)

        # Add the evaluated program to meta memory tracking
        self.meta_summarizer.add_evaluated_program(db_program)

        # Check if we should update meta memory after adding this program
        if self.meta_summarizer.should_update_meta(self.evo_config.meta_rec_interval):
            logger.info(
                f"Updating meta memory after processing "
                f"{len(self.meta_summarizer.evaluated_since_last_meta)} programs..."
            )
            best_program = self.db.get_best_program()
            updated_recs, meta_cost = self.meta_summarizer.update_meta_memory(
                best_program
            )
            if updated_recs:
                # Write meta output file using accumulated program count
                self.meta_summarizer.write_meta_output(str(self.results_dir))
                # Store meta cost for tracking
                if meta_cost > 0:
                    logger.info(
                        f"Meta recommendation generation cost: ${meta_cost:.4f}"
                    )
                    # Add meta cost to this program's metadata (the one that triggered the update)
                    if db_program.metadata is None:
                        db_program.metadata = {}
                    db_program.metadata["meta_cost"] = meta_cost
                    # Update the program in the database with the new metadata
                    import json

                    metadata_json = json.dumps(db_program.metadata)
                    self.db.cursor.execute(
                        "UPDATE programs SET metadata = ? WHERE id = ?",
                        (metadata_json, db_program.id),
                    )
                    self.db.conn.commit()

        if self.llm_selection is not None:
            if "model_name" not in db_program.metadata:
                logger.warning(
                    "No model_name found in program metadata, "
                    "unable to update model selection algorithm."
                )
            else:
                parent = (
                    self.db.get(db_program.parent_id) if db_program.parent_id else None
                )
                baseline = parent.combined_score if parent else None
                # None for a failed evaluation
                reward = db_program.combined_score
                model_name = db_program.metadata["model_name"]
                result = self.llm_selection.update(
                    arm=model_name,
                    reward=reward,
                    baseline=baseline,
                )
                if result and self.verbose:
                    normalized_score, baseline = result

                    def fmt(x):
                        return f"{x:.4f}" if isinstance(x, (float, int)) else "None"

                    logger.debug(
                        f"==> UPDATED LLM SELECTION: model: "
                        f"{model_name.split('/')[-1][-25:]}..., "
                        f"score: {fmt(normalized_score)}, "
                        f"raw score: {fmt(reward)}, baseline: {fmt(baseline)}"
                    )
                    self.llm_selection.print_summary()

        self.db.save()
        self._update_best_solution()

        # Note: Meta summarization check is now done after completed generations
        # are updated in the main loop to ensure correct timing

        # Save meta memory state after each job completion
        self._save_meta_memory()

    def _update_best_solution(self):
        """Checks and updates the best program."""
        best_programs = self.db.get_top_programs(n=1, correct_only=True)
        if not best_programs:
            if self.verbose:
                logger.debug(
                    "No correct programs found yet, cannot determine best solution."
                )
            return

        best_program = best_programs[0]

        if best_program.id == self.best_program_id:
            return  # No change

        self.best_program_id = best_program.id

        source_dir = f"{self.results_dir}/{FOLDER_PREFIX}_{best_program.generation}"
        best_dir = Path(self.results_dir) / "best"

        if best_dir.exists():
            shutil.rmtree(best_dir)

        shutil.copytree(source_dir, best_dir)

        if self.verbose:
            logger.info(
                f"New best program found: gen {best_program.generation}, "
                f"id {best_program.id[:6]}... "
                f"Copied to {best_dir}"
            )

    def run_patch(
        self,
        parent_program: Program,
        archive_programs: List[Program],
        top_k_programs: List[Program],
        generation: int,
        novelty_attempt: int = 1,
        resample_attempt: int = 1,
    ) -> tuple[Optional[str], dict, int]:
        """Run patch generation for a specific generation."""
        max_patch_attempts = self.evo_config.max_patch_attempts
        if self.verbose:
            logger.info(
                f"Edit Cycle {generation} -> {generation + 1}, "
                f"Max Patch Attempts: {max_patch_attempts}"
            )
        # Get current meta recommendations
        meta_recs, _, _ = self.meta_summarizer.get_current()
        # Construct edit / code change message
        patch_sys, patch_msg, patch_type = self.prompt_sampler.sample(
            parent=parent_program,
            archive_inspirations=archive_programs,
            top_k_inspirations=top_k_programs,
            meta_recommendations=meta_recs,
        )

        if patch_type in ["full", "cross"]:
            apply_patch = apply_full_patch
        elif patch_type == "diff":
            apply_patch = apply_diff_patch
        elif patch_type == "paper":
            raise NotImplementedError("Paper edit not implemented.")
            # apply_patch = apply_paper_patch
        else:
            raise ValueError(f"Invalid patch type: {patch_type}")

        total_costs = 0
        msg_history = []
        llm_kwargs = self.llm.get_kwargs()
        if self.llm_selection is not None:
            model_name = llm_kwargs["model_name"]
            self.llm_selection.update_submitted(model_name)
        code_diff = None  # Initialize code_diff
        num_applied_attempt = 0  # Initialize num_applied_attempt
        error_attempt = (
            "Max attempts reached without successful patch."  # Default error
        )
        patch_name = None
        patch_description = None
        output_path_attempt = None
        patch_txt_attempt = None
        patch_path = None
        diff_summary = {}

        for patch_attempt in range(max_patch_attempts):
            response = self.llm.query(
                msg=patch_msg,
                system_msg=patch_sys,
                msg_history=msg_history,
                llm_kwargs=llm_kwargs,
            )
            # print(response.content)
            if response is None or response.content is None:
                if self.verbose:
                    logger.info(
                        f"  PATCH ATTEMPT {patch_attempt + 1}/{max_patch_attempts} FAILURE. "
                        f"Error: LLM response content was None."
                    )
                # Prepare for next attempt or exit
                error_attempt = "LLM response content was None."
                num_applied_attempt = 0
                patch_txt_attempt = None
                if patch_attempt < max_patch_attempts - 1:
                    patch_msg = (
                        "The previous attempt to get an edit was not "
                        "successful because the LLM response was empty. "
                        "Try again."
                    )
                    if response:
                        msg_history = response.new_msg_history
                    continue
                else:  # Last attempt
                    break

            total_costs += response.cost  # Acc. cost
            patch_name = extract_between(
                response.content,
                "<NAME>",
                "</NAME>",
                False,
            )
            patch_description = extract_between(
                response.content,
                "<DESCRIPTION>",
                "</DESCRIPTION>",
                False,
            )

            # Apply the code patch (diff/full rewrite)
            (
                _,
                num_applied_attempt,
                output_path_attempt,
                error_attempt,
                patch_txt_attempt,
                patch_path,
            ) = apply_patch(
                original_str=parent_program.code,
                patch_str=response.content,
                patch_dir=f"{self.results_dir}/{FOLDER_PREFIX}_{generation}",
                language=self.evo_config.language,
                verbose=False,
            )

            if error_attempt is None and num_applied_attempt > 0:
                if patch_path:  # Ensure patch_path is not None
                    diff_summary = summarize_diff(
                        str(patch_path)
                    )  # Convert Path to str
                if self.verbose:
                    logger.info(
                        f"  PATCH ATTEMPT {patch_attempt + 1}/{max_patch_attempts} SUCCESS. "
                        f"Output: {output_path_attempt}, "
                        f"Patches Applied: {num_applied_attempt}."
                    )

                code_diff = patch_txt_attempt
                break  # Break from patch attempts
            else:
                error_str = (
                    str(error_attempt) if error_attempt else "No changes applied."
                )
                patch_msg = (
                    "The previous edit was not successful."
                    + " This was the error message: \n\n"
                    + error_str
                    + "\n\n Try again."
                )
                if self.verbose:
                    logger.info(
                        f"  PATCH ATTEMPT {patch_attempt + 1}/{max_patch_attempts} FAILURE. "
                        f"Error: '{error_str}', "
                        f"Patches Applied: {num_applied_attempt}."
                    )
                msg_history = response.new_msg_history
                code_diff = None
                if patch_attempt == max_patch_attempts - 1:  # Last attempt failed
                    # error_attempt is already set from apply_patch or default
                    pass

        # Only consider the diff summary for the original source file
        original_filename = f"original.{self.lang_ext}"
        if original_filename in diff_summary:
            diff_summary = diff_summary[original_filename]

        meta_edit_data = {
            "patch_type": patch_type,
            "api_costs": total_costs,
            "num_applied": num_applied_attempt,
            "patch_name": patch_name,
            "patch_description": patch_description,
            "error_attempt": error_attempt,
            "novelty_attempt": novelty_attempt,
            "resample_attempt": resample_attempt,
            "patch_attempt": patch_attempt + 1,
            **llm_kwargs,
            "llm_result": response.to_dict() if response else None,
            "diff_summary": diff_summary,
        }
        if self.verbose and num_applied_attempt > 0:
            self._print_metadata_table(meta_edit_data, generation)
        # Delete generation from meta_edit_data
        return code_diff, meta_edit_data, num_applied_attempt

    def get_code_embedding(self, exec_fname: str) -> tuple[List[float], float]:
        """Get the embedding of the code."""
        # Read the evaluated code
        try:
            evaluated_code = Path(exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read code for job {exec_fname}. Error: {e}")
            evaluated_code = ""
        if evaluated_code != "":
            # Get the embedding of the initial program
            try:
                if self.embedding is not None:
                    redacted_code = redact_immutable(evaluated_code, no_state=True)
                    if self.verbose:
                        logger.debug(
                            "=> EMBED: Code length - "
                            f"Original: {len(evaluated_code)} - "
                            f"Redacted: {len(redacted_code)}"
                        )

                    embedding_result, e_cost = self.embedding.get_embedding(
                        redacted_code
                    )
                else:
                    if self.verbose:
                        logger.debug("=> EMBED: No embedding model configured.")
                    embedding_result = []
                    e_cost = 0.0
                code_embedding = cast(List[float], embedding_result)
            except Exception as e:
                logger.warning(f"Could not embed code for job {exec_fname}. Error: {e}")
                code_embedding = []
                e_cost = 0.0
        else:
            code_embedding = []
            e_cost = 0.0
        return code_embedding, e_cost

    def _print_metadata_table(self, meta_data: dict, generation: int):
        """Display metadata in a formatted rich table."""
        # Create title with generation and attempt information
        title_parts = ["[bold magenta]Patch Metadata"]

        # Add generation if present
        if generation is not None:
            title_parts.append(
                f" - Gen {generation}/{self.evo_config.num_generations} - Novelty: {meta_data['novelty_attempt']}/{self.evo_config.max_novelty_attempts} - Resample: {meta_data['resample_attempt']}/{self.evo_config.max_patch_resamples} - Patch: {meta_data['patch_attempt']}/{self.evo_config.max_patch_attempts}"
            )

        # Add attempt information if present
        if all(
            key in meta_data
            for key in [
                "novelty_attempt",
                "resample_attempt",
                "patch_attempt",
                "generation",
            ]
        ):
            title_parts.append(
                f" (Novelty: {meta_data['novelty_attempt']}, "
                f"Resample: {meta_data['resample_attempt']}, "
                f"Patch: {meta_data['patch_attempt']})"
            )

        title_parts.append("[/bold magenta]")
        table = Table(
            title="".join(title_parts),
            show_header=True,
            header_style="bold cyan",
            border_style="magenta",
            box=rich.box.ROUNDED,
            width=120,  # Match display.py table width
        )
        table.add_column("Field", style="cyan bold", no_wrap=True, width=25)
        table.add_column("Value", style="green", overflow="fold", width=90)

        # Define display order and formatting for specific fields
        display_order = [
            "patch_type",
            "patch_name",
            "patch_description",
            "num_applied",
            "api_costs",
            "error_attempt",
        ]

        # Add ordered fields first
        for field_name in display_order:
            if field_name in meta_data:
                value = meta_data[field_name]
                if value is None:
                    formatted_value = "[dim]None[/dim]"
                elif field_name == "api_costs":
                    formatted_value = f"${value:.4f}"
                elif field_name == "error_attempt" and value is None:
                    formatted_value = "[green]Success[/green]"
                elif field_name == "error_attempt":
                    formatted_value = (
                        f"[red]{str(value)[:100]}...[/red]"
                        if len(str(value)) > 100
                        else f"[red]{value}[/red]"
                    )
                else:
                    formatted_value = str(value)

                table.add_row(field_name, formatted_value)

        # Add remaining fields (excluding llm_result, diff_summary, and header info)
        skip_fields = set(
            display_order
            + [
                "llm_result",
                "diff_summary",
                "generation",
                "novelty_attempt",
                "resample_attempt",
                "patch_attempt",
            ]
        )
        for field_key, field_value in meta_data.items():
            if field_key not in skip_fields:
                if field_value is None:
                    formatted_value = "[dim]None[/dim]"
                else:
                    formatted_value = (
                        str(field_value)[:100] + "..."
                        if len(str(field_value)) > 100
                        else str(field_value)
                    )
                table.add_row(field_key, formatted_value)

        # Add diff summary if available
        if "diff_summary" in meta_data and meta_data["diff_summary"]:
            diff_summary = meta_data["diff_summary"]
            if isinstance(diff_summary, dict):
                summary_text = ""
                for k, v in diff_summary.items():
                    summary_text += f"{k}: {v}; "
                table.add_row("diff_summary", summary_text.strip())
            else:
                table.add_row("diff_summary", str(diff_summary)[:200])

        self.console.print(table)

    def _save_meta_memory(self) -> None:
        """Save the meta memory state to disk."""
        meta_memory_path = Path(self.results_dir) / "meta_memory.json"
        self.meta_summarizer.save_meta_state(str(meta_memory_path))

    def _restore_meta_memory(self) -> None:
        """Restore the meta memory state from disk."""
        meta_memory_path = Path(self.results_dir) / "meta_memory.json"

        if self.verbose:
            logger.info(f"Attempting to restore meta memory from: {meta_memory_path}")

        success = self.meta_summarizer.load_meta_state(str(meta_memory_path))
        if success:
            logger.info("Successfully restored meta memory state")
        else:
            if meta_memory_path.exists():
                logger.warning(
                    f"Meta memory file exists but failed to load: {meta_memory_path}"
                )
            else:
                logger.info("No previous meta memory state found - starting fresh")

class TunaEvolutionRunner:
    """
    An evolution runner that supports the EvoTune algorithm.
    In the context of EvoTune, DPO training requires multiple generation attempts
    with the same prompt. This is incompatible with the ShinkaEvolve strategy of
    creating a different prompt for every novelty attempt.
    Note: this runner will ignore `self.evo_config.max_patch_resamples`.
    """

    def __init__(
        self,
        evo_config: EvolutionConfig,
        job_config: JobConfig,
        db_config: DatabaseConfig,
        verbose: bool = True,
        post_evaluation_hook: Optional[PostEvaluationHook] = None,
        run_config: Optional[Dict[str, Any]] = None,
    ):
        """
        Args:
            post_evaluation_hook: Called after each evaluated program is added
                to the database (see `shinka.core.task_hooks`).
            run_config: The resolved configuration of the launch, as plain
                data, recorded with the launch (see `shinka.core.provenance`).
        """
        self.evo_config = evo_config
        self.job_config = job_config
        self.db_config = db_config
        self.verbose = verbose
        self.post_evaluation_hook = post_evaluation_hook
        self.run_config = run_config
        # The weights the local model is served from (see `set_model_checkpoint`)
        self.model_checkpoint: Optional[Dict[str, Any]] = None

        print_gradient_logo((255, 0, 0), (255, 255, 255))
        if evo_config.results_dir is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.results_dir = f"results_{timestamp}"
        else:
            self.results_dir = Path(evo_config.results_dir)

        if verbose:
            # Create log file path in results directory
            log_filename = f"{self.results_dir}/evolution_run.log"
            Path(self.results_dir).mkdir(parents=True, exist_ok=True)

            # Set up logging with both console and file handlers
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                handlers=[
                    RichHandler(
                        show_time=False, show_level=False, show_path=False
                    ),  # Console output (clean)
                    logging.FileHandler(
                        log_filename, mode="a", encoding="utf-8"
                    ),  # File output (detailed)
                ],
            )
        
        self.logger = VerboseAdapter(logger, dict(verbose=verbose))

        # Log the initial setup information
        self.logger.info("=" * 80)
        start_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.logger.info(f"Evolution run started at {start_time}")
        self.logger.info(f"Results directory: {self.results_dir}")
        self.logger.info(f"Log file: {log_filename if verbose else None}")
        self.logger.info("=" * 80)
        

        # Check if we are resuming a run
        resuming_run = False
        db_path = Path(f"{self.results_dir}/{db_config.db_path}")
        if self.evo_config.results_dir is not None and db_path.exists():
            resuming_run = True

        # Initialize LLM selection strategy
        if evo_config.llm_dynamic_selection is None:
            self.llm_selection = None
        elif isinstance(evo_config.llm_dynamic_selection, BanditBase):
            self.llm_selection = evo_config.llm_dynamic_selection
        elif (evo_config.llm_dynamic_selection.lower() == "ucb") or (
            evo_config.llm_dynamic_selection.lower() == "ucb1"
        ):
            self.llm_selection = AsymmetricUCB(
                arm_names=evo_config.llm_models,
                **evo_config.llm_dynamic_selection_kwargs,
            )
        else:
            raise ValueError("Invalid llm_dynamic_selection")

        # Initialize database and scheduler
        db_config.db_path = str(db_path)
        embedding_model_to_use = (
            evo_config.embedding_model or "text-embedding-3-small"
        )
        self.db = ProgramDatabase(
            config=db_config, embedding_model=embedding_model_to_use
        )
        # Copies of the database for `tuna_status` and `tuna_export`
        self.snapshots = DatabaseSnapshots.from_config(db_config, self.results_dir)
        self.scheduler = JobScheduler(
            job_type=evo_config.job_type,
            config=job_config,  # type: ignore
            verbose=verbose,
        )
        
        if evo_config.async_llm_client_config is None:
            raise ValueError("async_llm_client_config cannot be None for TunaEvolutionRunner")
        self.llm = AsyncLLMClient(
            config=evo_config.async_llm_client_config,
            model_names=evo_config.llm_models,
            model_selection=self.llm_selection,
            **evo_config.llm_kwargs,
            verbose=verbose,
        )
        if evo_config.embedding_model is not None:
            self.embedding = EmbeddingClient(
                model_name=evo_config.embedding_model,
                verbose=verbose,
            )
        else:
            self.embedding = None

        if evo_config.meta_llm_models is not None:
            self.meta_llm = LLMClient(
                model_names=evo_config.meta_llm_models,
                **evo_config.meta_llm_kwargs,
                verbose=verbose,
            )
        else:
            self.meta_llm = None

        if evo_config.novelty_llm_models is not None:
            if evo_config.novelty_async_llm_client_config is None:
                raise ValueError("novelty_async_llm_client_config cannot be None for TunaEvolutionRunner") 
            self.novelty_llm = AsyncLLMClient(
                config=evo_config.novelty_async_llm_client_config,
                model_names=evo_config.novelty_llm_models,
                **evo_config.novelty_llm_kwargs,
                verbose=verbose,
            )
        else:
            self.novelty_llm = None

        # Initialize PromptSampler for handling LLM code prompts
        self.prompt_sampler = PromptSampler(
            task_sys_msg=evo_config.task_sys_msg,
            language=evo_config.language,
            patch_types=evo_config.patch_types,
            patch_type_probs=evo_config.patch_type_probs,
            use_text_feedback=evo_config.use_text_feedback,
        )

        # Initialize MetaSummarizer for meta-recommendations
        self.meta_summarizer = MetaSummarizer(
            meta_llm_client=self.meta_llm,
            language=evo_config.language,
            use_text_feedback=evo_config.use_text_feedback,
            max_recommendations=evo_config.meta_max_recommendations,
        )

        # Initialize NoveltyJudge for novelty assessment
        self.novelty_judge = AsyncNoveltyJudge(
            novelty_llm_client=self.novelty_llm,
            language=evo_config.language,
            similarity_threshold=evo_config.code_embed_sim_threshold,
            max_novelty_attempts=evo_config.max_novelty_attempts,
        )

        # Initialize rich console for formatted output
        self.console = Console()

        if self.evo_config.language == "cuda":
            self.lang_ext = "cu"
        elif self.evo_config.language == "cpp":
            self.lang_ext = "cpp"
        elif self.evo_config.language == "python":
            self.lang_ext = "py"
        elif self.evo_config.language == "rust":
            self.lang_ext = "rs"
        elif self.evo_config.language == "swift":
            self.lang_ext = "swift"
        elif self.evo_config.language in ["json", "json5"]:
            self.lang_ext = "json"
        else:
            msg = f"Language {self.evo_config.language} not supported"
            raise ValueError(msg)

        # Queue for managing parallel jobs
        self.running_jobs: List[RunningJob] = []
        self.best_program_id: Optional[str] = None
        self.semaphore = ReadableSemaphore(self.evo_config.max_parallel_jobs)
        # 'api_budget' or 'circuit_breaker' once the run decided to stop early
        self.stop_reason: Optional[str] = None

        resuming_run = self._resume_or_start(resuming_run)
        if resuming_run:
            logger.info("=" * 80)
            logger.info("RESUMING PREVIOUS EVOLUTION RUN")
            logger.info("=" * 80)
            logger.info(
                f"Resuming evolution from: {self.results_dir}\n"
                f"Found {self.completed_generations} "
                "previously completed generations."
            )
            logger.info("=" * 80)
            self._update_best_solution()
            # Restore meta memory state when resuming
            self._restore_meta_memory()

        record_launch(
            self.results_dir,
            resumed=resuming_run,
            first_generation=self.completed_generations,
            run_config=run_config,
            run_fingerprint=evo_config.run_fingerprint,
            init_program_path=evo_config.init_program_path,
            eval_program_path=getattr(job_config, "eval_program_path", None),
            copy_source_code=evo_config.copy_source_code,
        )

        # Save experiment configuration to a YAML file
        self._save_experiment_config(evo_config, job_config, db_config)

    def set_model_checkpoint(self, period: int, path: str) -> None:
        """The local model is served from `path` from now on: the weights of
        training period `period`, i.e. trained `period` times (0: the base
        model's weights, with or without training).

        The programs of the local model whose patch job is created afterwards
        are stamped with it (`metadata["model_checkpoint"]`). The launcher
        calls it between two calls to `run`, when no patch job is running.
        """
        self.model_checkpoint = {"period": period, "path": str(path)}
        logger.info(f"The local model is served from {path} (training period {period})")

    def _resume_or_start(self, resuming_run: bool) -> bool:
        """Sets up the state of the run from its database: the generation
        counters, the run fingerprint and the cost already spent.

        Args:
            resuming_run: whether the database of the run already existed.

        Returns:
            Whether the run is resumed: a database without any program (the
            previous process stopped during generation 0) starts a new run.

        Raises:
            RunFingerprintMismatch: if the run fingerprint of the configuration
                differs from the database's (see `_check_run_fingerprint`).
        """
        if resuming_run and self.db._count_programs_in_db() == 0:
            logger.warning(
                f"The database {self.db.config.db_path} holds no program (the "
                "previous run stopped during generation 0): starting a new run "
                "instead of resuming it."
            )
            resuming_run = False

        self._check_run_fingerprint(resuming_run)

        if resuming_run:
            self.completed_generations = self.db.last_iteration + 1
            # Generations below this one were left by an earlier process
            self._resume_boundary = self.completed_generations
            self._log_inherited_incomplete_generations()
            spent_before = cost_of_programs(self.db.get_all_program_metadata())
        else:
            self.completed_generations = 0
            self._resume_boundary = 0
            spent_before = 0.0
        self.next_generation_to_submit = self.completed_generations

        self.cost_ledger = CostLedger(self.evo_config.max_api_cost, spent_before=spent_before)
        if self.evo_config.max_api_cost is not None:
            logger.info(
                f"API cost cap: ${self.evo_config.max_api_cost:.2f}, "
                f"estimated spend so far: ${spent_before:.4f}"
            )
        return resuming_run

    def _check_run_fingerprint(self, resuming_run: bool) -> None:
        """Stamps the run fingerprint of the configuration into the database,
        or, when resuming, checks that it is the one stamped there.

        A database without a stamp (made before stamps existed, or without a
        fingerprint) is stamped, with `null` if the configuration declares no
        fingerprint: every database of this runner has the stamp, which tells
        `tuna_status` how it counts completed generations. A resumed run whose
        fingerprint differs from the stamp, or declares none when there is one,
        is refused unless `evo_config.allow_fingerprint_mismatch` is set; then
        it is re-stamped.
        """
        current = self.evo_config.run_fingerprint
        if not resuming_run:
            self.db.set_metadata_value(FINGERPRINT_METADATA_KEY, dump_fingerprint(current))
            return

        stored_text = self.db.get_metadata_value(FINGERPRINT_METADATA_KEY)
        stored = normalize_fingerprint(json.loads(stored_text)) if stored_text else None
        if stored is None:
            if current is not None:
                logger.info("The database has no run fingerprint: stamping it with the configuration's.")
            self.db.set_metadata_value(FINGERPRINT_METADATA_KEY, dump_fingerprint(current))
            return

        differences = fingerprint_differences(stored, current)
        if not differences:
            return
        details = "\n".join(f"  - {difference}" for difference in differences)
        if not self.evo_config.allow_fingerprint_mismatch:
            raise RunFingerprintMismatch(
                f"The run in {self.results_dir} was started with a different run "
                f"fingerprint, so its scores may not be comparable:\n{details}\n"
                "Use a new results directory, or set "
                "evo_config.allow_fingerprint_mismatch=true to resume it anyway."
            )
        logger.warning(
            "Resuming despite a different run fingerprint "
            f"(allow_fingerprint_mismatch is set):\n{details}"
        )
        if current is not None:
            self.db.set_metadata_value(FINGERPRINT_METADATA_KEY, dump_fingerprint(current))

    def _expected_programs(self, generation: int) -> int:
        """The number of programs of a complete generation in the database."""
        if generation == 0:
            return self.db.config.num_islands
        return self.evo_config.num_branches_per_generation

    def _log_inherited_incomplete_generations(self) -> None:
        """Warns about the generations an earlier process left incomplete: they
        are never resubmitted, and count as finished."""
        for gen_id in range(self._resume_boundary):
            found = len(self.db.get_programs_by_generation(generation=gen_id))
            expected = self._expected_programs(gen_id)
            if found < expected:
                logger.warning(
                    f"Generation {gen_id} has {found}/{expected} programs: an "
                    "earlier process stopped before it finished. It counts as "
                    "finished."
                )

    def _failed_generations_streak(self) -> int:
        """The number of the newest completed generations in a row without a
        correct program, among those completed by this process."""
        has_correct = self.db.get_generations_with_correct_program(
            self._resume_boundary, self.completed_generations
        )
        newest_first = [
            has_correct.get(gen_id, False)
            for gen_id in range(self.completed_generations - 1, self._resume_boundary - 1, -1)
        ]
        return failed_generations_streak(newest_first)

    def _check_stop_conditions(self) -> None:
        """Decides whether the run should start no new generation: the cost cap
        is reached, or the circuit breaker trips."""
        if self.stop_reason is not None:
            return
        if self.cost_ledger.exhausted():
            spent = self.cost_ledger.total
            self._stop(
                "api_budget",
                f"API cost cap reached: estimated spend ${spent:.4f} >= "
                f"${self.cost_ledger.max_cost:.4f}.",
            )
            return
        limit = self.evo_config.max_failed_generations
        if limit is not None:
            streak = self._failed_generations_streak()
            if streak >= limit:
                self._stop(
                    "circuit_breaker",
                    f"Circuit breaker: the last {streak} completed generations "
                    f"have no correct program (max_failed_generations: {limit}). "
                    "Check the API keys, the models and the evaluation harness.",
                )

    def _stop(self, reason: str, message: str) -> None:
        """Starts no new generation from now on; the ones in flight finish."""
        self.stop_reason = reason
        self._stop_message = message
        in_flight = self.next_generation_to_submit - self.completed_generations
        logger.warning(
            f"{message} Stopping the run: no new generation is started, "
            f"{in_flight} generation(s) in flight will finish."
        )
        self._write_stop_record(finished=in_flight == 0)

    def _write_stop_record(self, finished: bool) -> None:
        """Writes why the run stopped to its stop record file (rewritten once
        the generations in flight have finished)."""
        details: Dict[str, Any] = {
            "completed_generations": self.completed_generations,
            "num_generations": self.evo_config.num_generations,
            "generations_in_flight_finished": finished,
            "cost": self.cost_ledger.snapshot(),
        }
        if self.stop_reason == "circuit_breaker":
            details["max_failed_generations"] = self.evo_config.max_failed_generations
            details["failed_generations_streak"] = self._failed_generations_streak()
        path = Path(self.results_dir) / STOP_FILES[self.stop_reason]
        try:
            write_json_record(path, stop_record(self.stop_reason, self._stop_message, **details))
        except OSError as error:
            logger.warning(f"Could not write the stop record {path}: {error}")

    def _save_experiment_config(
        self,
        evo_config: EvolutionConfig,
        job_config: JobConfig,
        db_config: DatabaseConfig,
    ) -> None:
        """Save experiment configuration to a YAML file."""
        config_data = {
            "evolution_config": asdict(evo_config),
            "job_config": asdict(job_config),
            "database_config": asdict(db_config),
            "timestamp": datetime.now().isoformat(),
            "results_directory": str(self.results_dir),
        }

        config_path = Path(self.results_dir) / "experiment_config.yaml"
        config_path.parent.mkdir(parents=True, exist_ok=True)

        with config_path.open("w", encoding="utf-8") as f:
            yaml.dump(config_data, f, default_flow_style=False, indent=2)

        logger.info(f"Experiment configuration saved to {config_path}")

    async def start(self) -> None:
        """Starts this runner.
        
        Evaluates the initial program and adds it to the database.
        Should be called only once and before any calls to `run`.
        Important: the call to this method should return before
        any call to `run` is made.
        """

        max_jobs = self.evo_config.max_parallel_jobs
        target_gens = self.evo_config.num_generations
        logger.info(
            f"Starting evolution with {max_jobs} parallel jobs, "
            f"target: {target_gens} generations"
        )

        # Run generation 0 sequentially to populate the database
        if self.completed_generations == 0 and target_gens > 0:
            logger.info("Running generation 0 sequentially to initialize database...")
            await self._run_generation_0()
            self.completed_generations = 1
            self.next_generation_to_submit = 1
            logger.info(f"Completed generation 0, total: 1/{target_gens}")

    async def run(self, num_steps: int) -> None:
        """Runs evolution for a given number of generations.

        Advances the evolution algorithm by a given number of generations.
        Any calls to this method should occur after the call to `start` has
        returned.

        Args:
            num_steps:
                The number of additional generations that should be produced.
        """
        if self.stop_reason is not None:
            logger.warning(f"The run has stopped ({self.stop_reason}): not starting any generation.")
            return None

        max_jobs = self.evo_config.max_parallel_jobs
        target_gens = min(
            self.evo_config.num_generations,
            self.completed_generations + num_steps
        )

        logger.info(
            f"Running evolution for {num_steps} steps, "
            f"from Gen {self.completed_generations} to Gen {target_gens}"
        )

        async with asyncio.TaskGroup() as tg:
            # Main loop: monitor jobs and submit new ones
            while (
                self.completed_generations < target_gens or len(self.running_jobs) > 0
            ):
                # Check for completed jobs
                completed_jobs = self._check_completed_jobs()

                # Process completed jobs
                if completed_jobs:
                    for job in completed_jobs:
                        self._process_completed_job(job)
                    
                    # Update completed generations count
                    self._update_completed_generations()

                    self.logger.info(
                        f"Processed {len(completed_jobs)} jobs. "
                        f"Total completed generations: "
                        f"{self.completed_generations}/{target_gens}"
                    )

                # In a worker thread: the loop goes on meanwhile
                self.snapshots.start_if_due()

                # Check if we've completed all generations
                if self.completed_generations >= target_gens:
                    break

                can_submit = (
                    len(self.running_jobs) + self.semaphore.waiting_count < max_jobs
                    and self.next_generation_to_submit < target_gens
                )
                if can_submit:
                    # Checked before starting each generation only: the
                    # generations in flight always finish
                    self._check_stop_conditions()

                if self.stop_reason is not None:
                    # Every generation started has finished: nothing is in flight
                    if (
                        self.completed_generations >= self.next_generation_to_submit
                        and not self.running_jobs
                    ):
                        break
                elif can_submit:
                    # Submit new jobs to fill the queue
                    tg.create_task(self._submit_new_generation())

                # Wait a bit before checking again
                await asyncio.sleep(2)

            # All jobs are now handled by the main loop above

        if (
            self.stop_reason is None
            and self.completed_generations < self.evo_config.num_generations
        ):
            # The generations finished since the last submission were never
            # checked: check them before the launcher starts training. Every
            # generation started has finished, so the stop record is final.
            self._check_stop_conditions()

        logger.info("All pending generations completed, exiting evolution runner...")
        logger.info(
            f"Estimated API cost of the run so far: ${self.cost_ledger.total:.4f} "
            f"(this process: ${self.cost_ledger.spent_this_process:.4f})"
        )

        if self.stop_reason is not None:
            self._write_stop_record(finished=True)
        if (
            self.stop_reason is not None
            and self.completed_generations < self.evo_config.num_generations
        ):
            self._save_meta_memory()
            logger.warning(
                f"Run stopped early ({self.stop_reason}) after "
                f"{self.completed_generations}/{self.evo_config.num_generations} generations: "
                f"see {STOP_FILES[self.stop_reason]} in {self.results_dir}"
            )
        elif self.completed_generations == self.evo_config.num_generations:
            # Perform final meta summary for any remaining unprocessed programs
            best_program = self.db.get_best_program()
            self.meta_summarizer.perform_final_summary(str(self.results_dir), best_program)

            # Save final meta memory state
            self._save_meta_memory()

            self.db.print_summary()
            logger.info(f"Evolution completed! {self.completed_generations} generations")
            logger.info("=" * 80)
            end_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            logger.info(f"Evolution run ended at {end_time}")
            logger.info("=" * 80)

        # The last snapshot of the run, of an early stop, or of this evolution
        # period (the launcher calls `run` once per period)
        await asyncio.to_thread(self.snapshots.take_final)
        return None

    async def generate_initial_program(self):
        """Generate initial program with LLM, with retries."""
        llm_kwargs = self.llm.get_kwargs()

        sys_msg, user_msg = self.prompt_sampler.initial_program_prompt()
        msg_history = []
        total_costs = 0.0

        for attempt in range(self.evo_config.max_patch_attempts):
            response = await self.llm.query(
                msg=user_msg,
                system_msg=sys_msg,
                llm_kwargs=llm_kwargs,
                msg_history=msg_history,
            )
            # an empty reply is paid for too
            if response is not None and response.cost:
                total_costs += response.cost
                self.cost_ledger.charge("api", response.cost)
            if response is None or response.content is None:
                self.logger.info(
                    f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                    f"{self.evo_config.max_patch_attempts} "
                    "FAILURE. Error: LLM response content was None."
                )
                if attempt < self.evo_config.max_patch_attempts - 1:
                    user_msg = (
                        "The previous response was empty. Please try again "
                        "and provide the full code."
                    )
                    if response and response.new_msg_history:
                        msg_history = response.new_msg_history
                    continue
                else:
                    break

            initial_code = extract_between(
                response.content,
                f"```{self.evo_config.language}",
                "```",
                False,
            )

            if initial_code:
                patch_name = extract_between(
                    response.content, "<NAME>", "</NAME>", False
                )
                patch_description = extract_between(
                    response.content, "<DESCRIPTION>", "</DESCRIPTION>", False
                )
                if self.evo_config.language == "python":
                    comment_char = "#"
                else:
                    comment_char = "//"

                initial_code = (
                    f"{comment_char} EVOLVE-BLOCK-START\n"
                    f"{initial_code}\n"
                    f"{comment_char} EVOLVE-BLOCK-END\n"
                )

                self.logger.info(
                    f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                    f"{self.evo_config.max_patch_attempts} "
                    "SUCCESS."
                )
                return initial_code, patch_name, patch_description, total_costs
            else:  # code extraction failed
                self.logger.info(
                    f"  INITIAL PROGRAM ATTEMPT {attempt + 1}/"
                    f"{self.evo_config.max_patch_attempts} "
                    "FAILURE. Error: Could not extract code from response."
                )
                if attempt < self.evo_config.max_patch_attempts - 1:
                    user_msg = (
                        "Could not extract code from your last response. "
                        "Please make sure to enclose the code in "
                        "`<CODE>`...`</CODE>` tags."
                    )
                    msg_history = response.new_msg_history
                else:  # last attempt
                    break

        raise ValueError(
            "LLM failed to generate a valid initial program after "
            f"{self.evo_config.max_patch_attempts} attempts."
        )

    async def _run_generation_0(self):
        """Setup and run generation 0 to initialize the database."""
        initial_dir = str(self._program_dir(generation=0, branch_id=0))
        Path(initial_dir).mkdir(parents=True, exist_ok=True)
        exec_fname = f"{initial_dir}/main.{self.lang_ext}"
        results_dir = f"{initial_dir}/results"
        Path(results_dir).mkdir(parents=True, exist_ok=True)

        api_costs = 0.0
        patch_name = "initial_program"
        patch_description = "Initial program from file."
        patch_type = "init"

        if self.evo_config.init_program_path:
            self.logger.info(
                f"Copying initial program from {self.evo_config.init_program_path} to {exec_fname}"
            )
            shutil.copy(self.evo_config.init_program_path, exec_fname)
        else:
            self.logger.info(
                "`init_program_path` not provided, "
                "generating initial program with LLM..."
            )
            initial_code, patch_name, patch_description, api_costs = (
                await self.generate_initial_program()
            )
            with open(exec_fname, "w", encoding="utf-8") as f:
                f.write(initial_code)

            self.logger.info(f"Initial program generated and saved to {exec_fname}")

        # Run the evaluation synchronously
        results, rtime = self.scheduler.run(exec_fname, results_dir)

        code_embedding, e_cost = self.get_code_embedding(exec_fname)

        # Read the evaluated code for database insertion
        try:
            evaluated_code = Path(exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read code for job {exec_fname}. Error: {e}")
            evaluated_code = ""

        outcome = classify_job_results(self.scheduler, results, rtime)

        # Add the program to the database
        db_program = Program(
            id=str(uuid.uuid4()),
            code=evaluated_code,
            language=self.evo_config.language,
            parent_id=None,
            generation=0,
            archive_inspiration_ids=[],
            top_k_inspiration_ids=[],
            code_diff=None,
            embedding=code_embedding,
            correct=outcome.correct,
            combined_score=outcome.combined_score,
            public_metrics=outcome.public_metrics,
            private_metrics=outcome.private_metrics,
            text_feedback=outcome.text_feedback,
            metadata={
                "compute_time": rtime,
                "api_costs": api_costs,
                "embed_cost": e_cost,
                "novelty_cost": 0.0,  # No novelty cost for generation 0
                "patch_type": patch_type,
                "patch_name": patch_name,
                "patch_description": patch_description,
                "stdout_log": outcome.stdout_log,
                "stderr_log": outcome.stderr_log,
                EVALUATION_METADATA_KEY: outcome.metadata(),
            },
        )

        self.db.add(db_program, verbose=True)
        run_post_evaluation_hook(self.post_evaluation_hook, db_program, results_dir)
        if self.llm_selection is not None:
            if db_program.combined_score is not None:
                self.llm_selection.set_baseline_score(db_program.combined_score)
            else:
                logger.warning(
                    "The initial program has no score, "
                    "the LLM selection keeps its default baseline."
                )
        self.db.save()
        self._update_best_solution()

        # Add the evaluated program to meta memory tracking
        self.meta_summarizer.add_evaluated_program(db_program)

        # Check if we should update meta memory after adding this program
        self._maybe_update_meta_memory(db_program)

        # Save meta memory state after each job completion
        self._save_meta_memory()

    def _maybe_update_meta_memory(self, db_program: Program) -> None:
        """Updates the meta-recommendations if it is time to, after adding
        `db_program` to the database, and records the cost of the update."""
        if not self.meta_summarizer.should_update_meta(self.evo_config.meta_rec_interval):
            return
        logger.info(
            f"Updating meta memory after processing "
            f"{len(self.meta_summarizer.evaluated_since_last_meta)} programs..."
        )
        best_program = self.db.get_best_program()
        updated_recs, meta_cost = self.meta_summarizer.update_meta_memory(best_program)
        if updated_recs:
            self.meta_summarizer.write_meta_output(str(self.results_dir))
        if not meta_cost or meta_cost <= 0:
            return
        # Charged and recorded even if the update failed: its queries were paid for
        self.cost_ledger.charge("meta", meta_cost)
        logger.info(f"Meta recommendation generation cost: ${meta_cost:.4f}")
        # Recorded on the program that triggered the update, the record the
        # cost of the run is rebuilt from after a restart
        metadata = dict(db_program.metadata or {})
        metadata["meta_cost"] = metadata.get("meta_cost", 0.0) + meta_cost
        db_program.metadata = metadata
        self.db.cursor.execute(
            "UPDATE programs SET metadata = ? WHERE id = ?",
            (json.dumps(metadata), db_program.id),
        )
        self.db.conn.commit()

    def _update_completed_generations(self):
        """
        Update the count of completed generations from the database.
        The count is the number of generations from 0 up to the first one that
        is not complete, so it advances sequentially without gaps.

        Every branch of a generation adds exactly one program, even if its
        patch or its evaluation failed, so a generation of this process is
        complete once it has all of them. A generation left incomplete by an
        earlier process (below `self._resume_boundary`) is never resubmitted:
        it counts as complete.
        """
        last_gen = self.db.last_iteration
        if last_gen == -1:
            self.completed_generations = 0
            return

        # Check for contiguous generations from 0 up to last_gen
        completed_up_to = 0
        for gen_id in range(last_gen + 1):
            if gen_id < self._resume_boundary:
                completed_up_to = gen_id + 1
                continue
            target = self._expected_programs(gen_id)
            num_programs = len(self.db.get_programs_by_generation(generation=gen_id))
            self.logger.info(f"Gen {gen_id} has {num_programs}/{target} programs in the database")
            if num_programs == target:
                completed_up_to = gen_id + 1
            else:
                # Found a gap, so contiguous sequence is broken
                self.completed_generations = completed_up_to
                return

        self.completed_generations = completed_up_to

    async def _submit_new_generation(self) -> None:
        """Submit to the queue the jobs related to a new generation."""
        current_gen = self.next_generation_to_submit

        if current_gen >= self.evo_config.num_generations:
            return

        self.next_generation_to_submit += 1

        # Get current meta-recommendations for this job
        meta_recommendations = self.meta_summarizer.get_current()

        if current_gen == 0:
            patch_job = PatchJob(
                runner=self,
                current_gen=current_gen,
                branch_id = 0,
                parent_program=None,
                archive_programs=[],
                top_k_programs=[],
                system_msg="",
                user_msg="",
                patch_type="",
                meta_recommendations=meta_recommendations
            )
            await patch_job.run()
            return
        
        # Sample parent/archive/top_k only once per generation
        parent_program, archive_programs, top_k_programs = self.db.sample(
            target_generation=current_gen,
            novelty_attempt=None,
            max_novelty_attempts=None,
            resample_attempt=None,
            max_resample_attempts=None,
        )

        self.logger.info(f"Edit Cycle {current_gen} -> {current_gen + 1}")

        meta_recs, _, _ = meta_recommendations

        # Sample the system and user messages only once per generation
        system_msg, user_msg, patch_type = self.prompt_sampler.sample(
            parent=parent_program,
            archive_inspirations=archive_programs,
            top_k_inspirations=top_k_programs,
            meta_recommendations=meta_recs
        )

        async with asyncio.TaskGroup() as tg:
            for branch_id in range(self.evo_config.num_branches_per_generation):
                patch_job = PatchJob(
                    runner=self,
                    current_gen=current_gen,
                    branch_id=branch_id,
                    parent_program=parent_program,
                    archive_programs=archive_programs,
                    top_k_programs=top_k_programs,
                    system_msg=system_msg,
                    user_msg=user_msg,
                    patch_type=patch_type,
                    meta_recommendations=meta_recommendations
                )
                tg.create_task(patch_job.run())

    def _check_completed_jobs(self) -> List[RunningJob]:
        """Check for completed jobs and return them."""
        completed = []
        still_running = []

        for job in self.running_jobs:
            is_running = self.scheduler.check_job_status(job)
            if not is_running:
                # Job completed
                self.logger.info(f"Job {job.job_id} completed!")
                completed.append(job)
            else:
                # Job still running
                still_running.append(job)

        self.running_jobs = still_running
        return completed

    def _process_completed_job(self, job: RunningJob):
        """Process a completed job and add results to database."""
        end_time = time.time()
        rtime = end_time - job.start_time

        # Get job results
        results = self.scheduler.get_job_results(job.job_id, job.results_dir)

        # Read the evaluated code
        try:
            evaluated_code = Path(job.exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read code for job {job.job_id}. Error: {e}")
            evaluated_code = ""

        # Use pre-computed embedding and novelty costs
        code_embedding = job.code_embedding
        e_cost = job.embed_cost
        n_cost = job.novelty_cost
        self.logger.debug(
            f"=> Using pre-computed embedding for job {job.job_id}, "
            f"embed cost: {e_cost:.4f}, novelty cost: {n_cost:.4f}"
        )

        outcome = classify_job_results(self.scheduler, results, rtime)

        # Add the program to the database
        db_program = Program(
            id=str(uuid.uuid4()),
            code=evaluated_code,
            language=self.evo_config.language,
            parent_id=job.parent_id,
            branch_id=job.branch_id,
            generation=job.generation,
            archive_inspiration_ids=job.archive_insp_ids,
            top_k_inspiration_ids=job.top_k_insp_ids,
            code_diff=job.code_diff,
            embedding=code_embedding,
            correct=outcome.correct,
            combined_score=outcome.combined_score,
            public_metrics=outcome.public_metrics,
            private_metrics=outcome.private_metrics,
            text_feedback=outcome.text_feedback,
            metadata={
                "compute_time": rtime,
                **(job.meta_patch_data or {}),
                "embed_cost": e_cost,
                "novelty_cost": n_cost,
                "stdout_log": outcome.stdout_log,
                "stderr_log": outcome.stderr_log,
                EVALUATION_METADATA_KEY: outcome.metadata(),
            },
        )
        self.db.add(db_program, verbose=True)
        run_post_evaluation_hook(self.post_evaluation_hook, db_program, job.results_dir)

        # Add the evaluated program to meta memory tracking
        self.meta_summarizer.add_evaluated_program(db_program)

        # Check if we should update meta memory after adding this program
        self._maybe_update_meta_memory(db_program)

        if self.llm_selection is not None:
            if "model_name" not in db_program.metadata:
                logger.warning(
                    "No model_name found in program metadata, "
                    "unable to update model selection algorithm."
                )
            else:
                parent = (
                    self.db.get(db_program.parent_id) if db_program.parent_id else None
                )
                baseline = parent.combined_score if parent else None
                # None for a failed evaluation
                reward = db_program.combined_score
                model_name = db_program.metadata["model_name"]
                result = self.llm_selection.update(
                    arm=model_name,
                    reward=reward,
                    baseline=baseline,
                )
                if result:
                    normalized_score, baseline = result

                    def fmt(x):
                        return f"{x:.4f}" if isinstance(x, (float, int)) else "None"

                    self.logger.debug(
                        f"==> UPDATED LLM SELECTION: model: "
                        f"{model_name.split('/')[-1][-25:]}..., "
                        f"score: {fmt(normalized_score)}, "
                        f"raw score: {fmt(reward)}, baseline: {fmt(baseline)}"
                    )

                    if self.verbose:
                        self.llm_selection.print_summary()

        self.db.save()
        self._update_best_solution()

        # Note: Meta summarization check is now done after completed generations
        # are updated in the main loop to ensure correct timing

        # Save meta memory state after each job completion
        self._save_meta_memory()

    def _program_dir(self, generation: int, branch_id: int) -> Path:
        """The folder of a program's files (see `program_dirname`)."""
        return Path(self.results_dir) / program_dirname(
            generation, branch_id, self.evo_config.num_branches_per_generation
        )

    def _update_best_solution(self):
        """Checks and updates the best program, and copies its folder to `best/`."""
        best_programs = self.db.get_top_programs(n=1, correct_only=True)
        if not best_programs:
            self.logger.debug(
                "No correct programs found yet, cannot determine best solution."
            )
            return

        best_program = best_programs[0]

        if best_program.id == self.best_program_id:
            return  # No change

        self.best_program_id = best_program.id

        source_dir = self._program_dir(best_program.generation, best_program.branch_id or 0)
        best_dir = Path(self.results_dir) / "best"

        if not source_dir.is_dir():
            logger.warning(
                f"New best program (gen {best_program.generation} branch "
                f"{best_program.branch_id}, id {best_program.id[:6]}...), but its "
                f"folder {source_dir} is missing: {best_dir} is not updated."
            )
            return

        replace_with_copy(source_dir, best_dir)

        self.logger.info(
            f"New best program found: gen {best_program.generation} branch {best_program.branch_id}, "
            f"id {best_program.id[:6]}... "
            f"Copied to {best_dir}"
        )

    def get_code_embedding(self, exec_fname: str) -> tuple[List[float], float]:
        """Get the embedding of the code."""
        # Read the evaluated code
        try:
            evaluated_code = Path(exec_fname).read_text(encoding="utf-8")
        except Exception as e:
            logger.warning(f"Could not read code for job {exec_fname}. Error: {e}")
            evaluated_code = ""
        if evaluated_code != "":
            # Get the embedding of the initial program
            try:
                if self.embedding is not None:
                    redacted_code = redact_immutable(evaluated_code, no_state=True)
                    self.logger.debug(
                        "=> EMBED: Code length - "
                        f"Original: {len(evaluated_code)} - "
                        f"Redacted: {len(redacted_code)}"
                    )

                    embedding_result, e_cost = self.embedding.get_embedding(
                        redacted_code
                    )
                else:
                    self.logger.debug("=> EMBED: No embedding model configured.")
                    embedding_result = []
                    e_cost = 0.0
                code_embedding = cast(List[float], embedding_result)
            except Exception as e:
                logger.warning(f"Could not embed code for job {exec_fname}. Error: {e}")
                code_embedding = []
                e_cost = 0.0
        else:
            code_embedding = []
            e_cost = 0.0
        # The only place embeddings are paid for: charged here, once
        self.cost_ledger.charge("embedding", e_cost)
        return code_embedding, e_cost

    def _print_metadata_table(self, meta_data: dict, generation: int, branch_id: int):
        """Display metadata in a formatted rich table."""
        # Create title with generation and attempt information
        title_parts = ["[bold magenta]Patch Metadata"]

        # Add generation if present
        if generation is not None:
            title_parts.append(
                f" - Gen {generation}/{self.evo_config.num_generations} Branch {branch_id}/{self.evo_config.num_branches_per_generation}"
                f" - Novelty: {meta_data['novelty_attempt']}/{self.evo_config.max_novelty_attempts}"
                f" - Resample: {meta_data['resample_attempt']}/{self.evo_config.max_patch_resamples}"
                f" - Patch: {meta_data['patch_attempt']}/{self.evo_config.max_patch_attempts}"
            )

        # Add attempt information if present
        if all(
            key in meta_data
            for key in [
                "novelty_attempt",
                "resample_attempt",
                "patch_attempt",
                "generation",
            ]
        ):
            title_parts.append(
                f" (Novelty: {meta_data['novelty_attempt']}, "
                f"Resample: {meta_data['resample_attempt']}, "
                f"Patch: {meta_data['patch_attempt']})"
            )

        title_parts.append("[/bold magenta]")
        table = Table(
            title="".join(title_parts),
            show_header=True,
            header_style="bold cyan",
            border_style="magenta",
            box=rich.box.ROUNDED,
            width=120,  # Match display.py table width
        )
        table.add_column("Field", style="cyan bold", no_wrap=True, width=25)
        table.add_column("Value", style="green", overflow="fold", width=90)

        # Define display order and formatting for specific fields
        display_order = [
            "patch_type",
            "patch_name",
            "patch_description",
            "num_applied",
            "api_costs",
            "error_attempt",
        ]

        # Add ordered fields first
        for field_name in display_order:
            if field_name in meta_data:
                value = meta_data[field_name]
                if value is None:
                    formatted_value = "[dim]None[/dim]"
                elif field_name == "api_costs":
                    formatted_value = f"${value:.4f}"
                elif field_name == "error_attempt" and value is None:
                    formatted_value = "[green]Success[/green]"
                elif field_name == "error_attempt":
                    formatted_value = (
                        f"[red]{str(value)[:100]}...[/red]"
                        if len(str(value)) > 100
                        else f"[red]{value}[/red]"
                    )
                else:
                    formatted_value = str(value)

                table.add_row(field_name, formatted_value)

        # Add remaining fields (excluding llm_result, diff_summary, and header info)
        skip_fields = set(
            display_order
            + [
                "llm_result",
                "diff_summary",
                "generation",
                "novelty_attempt",
                "resample_attempt",
                "patch_attempt",
            ]
        )
        for field_key, field_value in meta_data.items():
            if field_key not in skip_fields:
                if field_value is None:
                    formatted_value = "[dim]None[/dim]"
                else:
                    formatted_value = (
                        str(field_value)[:100] + "..."
                        if len(str(field_value)) > 100
                        else str(field_value)
                    )
                table.add_row(field_key, formatted_value)

        # Add diff summary if available
        if "diff_summary" in meta_data and meta_data["diff_summary"]:
            diff_summary = meta_data["diff_summary"]
            if isinstance(diff_summary, dict):
                summary_text = ""
                for k, v in diff_summary.items():
                    summary_text += f"{k}: {v}; "
                table.add_row("diff_summary", summary_text.strip())
            else:
                table.add_row("diff_summary", str(diff_summary)[:200])

        self.console.print(table)

    def _save_meta_memory(self) -> None:
        """Save the meta memory state to disk."""
        meta_memory_path = Path(self.results_dir) / "meta_memory.json"
        self.meta_summarizer.save_meta_state(str(meta_memory_path))

    def _restore_meta_memory(self) -> None:
        """Restore the meta memory state from disk."""
        meta_memory_path = Path(self.results_dir) / "meta_memory.json"

        self.logger.info(f"Attempting to restore meta memory from: {meta_memory_path}")

        success = self.meta_summarizer.load_meta_state(str(meta_memory_path))
        if success:
            logger.info("Successfully restored meta memory state")
        else:
            if meta_memory_path.exists():
                logger.warning(
                    f"Meta memory file exists but failed to load: {meta_memory_path}"
                )
            else:
                logger.info("No previous meta memory state found - starting fresh")

