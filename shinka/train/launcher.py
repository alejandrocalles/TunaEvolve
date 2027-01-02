import gc
import json
import time
import pathlib
import logging
import shutil
import contextlib
from typing import Any, Dict, Iterator, Optional

import torch
from huggingface_hub import list_repo_files, snapshot_download

from shinka.core import TunaEvolutionRunner
from shinka.llm.client import local_vllm_model_ids, set_local_vllm_server
from .distributed import PREFERENCE_PAIRS_FILE, run_dpo_training
from .configuration import DPOTrainingConfig
from .dataset import build_dpo_dataset, EmptyPreferenceDatasetError
from shinka.vllm import VLLMServer, VLLMConfig

logger = logging.getLogger(__name__)

# the durations of the phases of each period, one JSON object per line, in
# `training_config.log_dir` (by default, `base_output_dir`)
PERIOD_TIMINGS_FILE = "period_timings.jsonl"

class TunaEvolveLauncher:
    def __init__(
        self,
        evolution_runner: TunaEvolutionRunner,
        training_config: DPOTrainingConfig,
        vllm_config: VLLMConfig,
        verbose: bool = False,
    ):
        self.evolution_runner = evolution_runner
        self.training_config = training_config
        self.vllm_config = vllm_config
        self.verbose = verbose

        self.base_output_dir = pathlib.Path(self.training_config.base_output_dir)
        self.log_dir: Optional[pathlib.Path] = (
            pathlib.Path(self.training_config.log_dir) if self.training_config.log_dir else None
        )

    async def launch(self) -> None:
        """Start this launcher."""

        training_enabled = self.training_config.evotune.training_enabled
        # before evaluating the initial program, to fail early
        try:
            model_id = check_launch(self.evolution_runner.evo_config, self.training_config)
        except ValueError as error:
            logger.error(f"{error}. Exiting...")
            return
        if training_enabled:
            self._clear_period_timings()

        await self.evolution_runner.start()
        num_generations = self.evolution_runner.evo_config.num_generations

        if num_generations == 0:
            logger.warning(f"num_generations was 0, exiting...")
            return

        if not training_enabled:
            logger.warning(f"Training disabled, running evolution runner for {num_generations} generations")
            if model_id is None:
                logger.info("No local model is used: not starting a vLLM server")
                await self.evolution_runner.run(num_steps=num_generations)
                return

            vllm_server = VLLMServer(
                model_path_or_id=model_id,
                served_model_name=model_id,
                config=self.vllm_config,
            )
            # the base model's weights, as in period 0 of a run with training
            self.evolution_runner.set_model_checkpoint(period=0, path=model_id)
            with self._serving(vllm_server):
                await self.evolution_runner.run(num_steps=num_generations)

            return

        period_index = 0
        self._copy_base_model(model_id, self._save_path(period_index=period_index))

        num_generations_per_period = self.training_config.evotune.num_generations_per_period

        while True:
            # ==================================================================
            #       Evolution
            # ==================================================================
            timings: Dict[str, Any] = {"period": period_index}
            start = time.perf_counter()
            vllm_server = VLLMServer(
                model_path_or_id=self._save_dir(period_index=period_index),
                served_model_name=model_id,
                config=self.vllm_config,
                log_subdir=self._period_name(period_index),
            )
            self.evolution_runner.set_model_checkpoint(
                period=period_index, path=self._save_dir(period_index=period_index)
            )
            with self._serving(vllm_server):
                timings["vllm_startup_s"] = time.perf_counter() - start
                await self.evolution_runner.run(num_steps=num_generations_per_period)
            # includes stopping the server
            timings["evolution_s"] = time.perf_counter() - start - timings["vllm_startup_s"]

            if self.evolution_runner.completed_generations >= num_generations:
                self._record_timings(timings)
                break

            if self.evolution_runner.stop_reason is not None:
                logger.warning(
                    f"Stopping after {self.evolution_runner.completed_generations}/{num_generations} "
                    f"generations: the evolution run stopped ({self.evolution_runner.stop_reason})"
                )
                self._record_timings(timings)
                break

            # ==================================================================
            #       Training
            # ==================================================================
            start = time.perf_counter()
            evotune = self.training_config.evotune
            try:
                dataset = build_dpo_dataset(
                    self.evolution_runner.db.get_all_programs(),
                    dataset_window=evotune.dataset_window,
                    percentile_threshold_for_chosen_program=evotune.percentile_threshold_for_chosen_program,
                )
            except EmptyPreferenceDatasetError:
                logger.error(
                    f"Stopping after {self.evolution_runner.completed_generations}/{num_generations} "
                    f"generations: no preference pairs could be built for training period {period_index + 1}"
                )
                self._record_timings(timings)
                return
            timings["dataset_s"] = time.perf_counter() - start
            timings["preference_pairs"] = len(dataset)

            start = time.perf_counter()
            try:
                plan, report = run_dpo_training(
                    dataset=dataset,
                    model_dir=self._save_dir(period_index=period_index),
                    checkpoints_dir=self._base_checkpoints_dir(period_index=period_index + 1),
                    save_dir=self._save_dir(period_index=period_index + 1),
                    training_config=self.training_config,
                    log_dir=self._training_log_dir(period_index=period_index + 1),
                )
            except EmptyPreferenceDatasetError as error:
                logger.error(
                    f"Stopping after {self.evolution_runner.completed_generations}/{num_generations} "
                    f"generations: no preference pair is left to train on in training period "
                    f"{period_index + 1}: {error}"
                )
                self._record_timings(timings)
                return
            self._warn_if_latest_generations_untrained(period_index, report.pairs)
            gc.collect()
            torch.cuda.empty_cache()
            timings["training_s"] = time.perf_counter() - start
            timings["training_strategy"] = plan.strategy
            timings["training_processes"] = plan.num_processes
            timings["training_phases_s"] = report.timings
            # how many pairs were trained on, dropped or truncated (max_length)
            timings["training_pairs"] = report.pairs
            self._record_timings(timings)
            period_index += 1
    
    def _warn_if_latest_generations_untrained(self, period_index: int, pairs: Dict[str, Any]) -> None:
        """Warns if the training after evolution period `period_index` trains
        on no pair of the generations of that period, e.g. because their
        prompts grew longer than `max_length`."""
        if "generations_trained" not in pairs:
            return
        per_period = self.training_config.evotune.num_generations_per_period
        # generation 0 is evaluated before the first evolution period
        first, last = period_index * per_period + 1, (period_index + 1) * per_period
        if not set(range(first, last + 1)) & set(pairs["generations_trained"]):
            available = sorted(set(range(first, last + 1)) & set(pairs.get("generations", [])))
            logger.warning(
                f"Training period {period_index + 1} trains on no preference pair of the last evolution period "
                f"(generations {first}-{last}): "
                + (f"the pairs of generation(s) {available} are dropped, see the warnings above"
                   if available else "it produced no preference pair")
            )

    def _clear_period_timings(self) -> None:
        """Removes the durations of a previous run from `PERIOD_TIMINGS_FILE`,
        so that the file only holds the periods of this run.

        A run that recorded durations also created checkpoint folders, which
        `check_no_previous_training` refuses: a file left here comes from a
        run whose checkpoint folders were removed.
        """
        path = self._timings_path
        if path.exists():
            logger.warning(f"Removing {path}, which holds the durations of the periods of a previous run")
            path.unlink()

    def _record_timings(self, timings: Dict[str, Any]) -> None:
        """Logs the durations of the phases of a period and appends them to
        `PERIOD_TIMINGS_FILE`."""
        summary = ", ".join(
            f"{name.removesuffix('_s')} {value:.0f}s" for name, value in timings.items()
            if name.endswith("_s") and isinstance(value, (int, float))
        )
        phases = timings.get("training_phases_s") or {}
        if phases:
            summary += " (training: " + ", ".join(
                f"{name.removesuffix('_s')} {value:.0f}s" for name, value in phases.items()
            ) + ")"
        logger.info(f"Period {timings['period']} durations: {summary}")
        try:
            self._timings_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self._timings_path, "a") as file:
                file.write(json.dumps(timings) + "\n")
        except OSError as error:
            logger.warning(f"Could not save the durations of period {timings['period']}: {error}")

    @staticmethod
    @contextlib.contextmanager
    def _serving(server: VLLMServer) -> Iterator[VLLMServer]:
        """Runs `server` and points the clients of local models at it."""
        with server:
            set_local_vllm_server(server.base_url, server.api_key)
            yield server

    @staticmethod
    def _copy_base_model(model_id: str, destination: pathlib.Path) -> None:
        """Copies the files of the base model to `destination`, which is served
        during the first evolution period and trained in the first training period.

        The files are copied rather than loaded and saved again with
        `from_pretrained`/`save_pretrained`, which would hold the whole model in
        RAM (in float32 unless a dtype is given) only to write it back to disk.

        Args:
            model_id:
                A local folder of weights, or a Hugging Face model id, whose
                files are downloaded to the Hugging Face cache first.
            destination:
                The folder to copy the files to; it must not exist yet.
        """
        source = pathlib.Path(model_id)
        if not source.is_dir():
            logger.info(f"Downloading model {model_id}...")
            # skip weights in formats that transformers and vLLM don't load here:
            # original checkpoints (e.g. `original/*.pth`), GGUF, ONNX, TF, Flax...
            ignore_patterns = ["original/*", "*.pth", "*.pt", "*.gguf", "*.onnx", "*.h5", "*.msgpack", "*.ot"]
            if any(name.endswith(".safetensors") for name in list_repo_files(model_id)):
                ignore_patterns.append("*.bin")
            source = pathlib.Path(snapshot_download(model_id, ignore_patterns=ignore_patterns))
        logger.info(f"Copying model {model_id} for period 0 to {destination}...")
        # the Hugging Face cache holds symlinks to its blobs: copy the files they point to
        shutil.copytree(source, destination, symlinks=False, ignore=shutil.ignore_patterns(".cache"))

    @property
    def _timings_path(self) -> pathlib.Path:
        return (self.log_dir or self.base_output_dir) / PERIOD_TIMINGS_FILE

    def _training_log_dir(self, period_index: int) -> Optional[str]:
        """The folder of the records of the training that produces the model of
        period `period_index`, e.g. `<log_dir>/period_03` (named like the
        folders of the vLLM logs, where `period_03` serves that model); `None`
        to keep them in its checkpoints folder."""
        if self.log_dir is None:
            return None
        return str(self.log_dir / self._period_name(period_index))

    def _period_name(self, period_index: int) -> str:
        """The name of the period in folder names, e.g. "period_03"."""
        num_digits = len(str(self._num_training_periods))
        return f"period_{period_index:0{num_digits}d}"

    def _base_checkpoints_path(self, period_index: int) -> pathlib.Path:
        return self.base_output_dir.joinpath(f"checkpoints_for_{self._period_name(period_index)}")
    
    def _base_checkpoints_dir(self, period_index: int) -> str:
        return str(self._base_checkpoints_path(period_index))
    
    def _save_path(self, period_index: int) -> pathlib.Path:
        """The path where the final model of a training period should be saved."""
        return self._base_checkpoints_path(period_index).joinpath("latest")
    
    def _save_dir(self, period_index: int) -> str:
        """The directory where the final model of a training period should be saved."""
        return str(self._save_path(period_index))

    @property
    def _num_training_periods(self):
        if self.evolution_runner.evo_config.num_generations <= 0:
            return 0
        return (self.evolution_runner.evo_config.num_generations - 1) // self.training_config.evotune.num_generations_per_period
    
    def _served_model_id(self) -> Optional[str]:
        """See `served_model_id`."""
        return served_model_id(self.evolution_runner.evo_config, self.training_config)


def check_launch(evo_config: Any, training_config: DPOTrainingConfig) -> Optional[str]:
    """Checks that a run can be launched with these configurations, before the
    evolution runner is built: `main.py` calls it first, so that a refused
    launch leaves no trace in the run's folder (such as a launch record), and
    `TunaEvolveLauncher.launch` calls it again.

    Returns:
        The model the vLLM server will serve (see `served_model_id`).

    Raises:
        ValueError: if the models don't fit a single vLLM server, or if the
            training would overwrite the checkpoints or logs of a previous run.
    """
    model_id = served_model_id(evo_config, training_config)
    if training_config.evotune.training_enabled:
        check_no_previous_training(training_config)
    return model_id


def check_no_previous_training(training_config: DPOTrainingConfig) -> None:
    """Checks that no checkpoints or training logs of a previous run would be
    overwritten.

    Resuming training from existing checkpoints is not supported: training
    always starts again from period 0, which would overwrite them.

    Raises:
        ValueError: if there are any.
    """
    base_output_dir = pathlib.Path(training_config.base_output_dir)
    existing = sorted(base_output_dir.glob("checkpoints_for_period_*"))
    if existing:
        raise ValueError(
            f"Found {len(existing)} existing checkpoint folder(s) in {base_output_dir} "
            f"(e.g. {existing[0]}). Resuming training is not supported and would overwrite "
            f"them: move or delete them, or set a different base_output_dir"
        )
    if training_config.log_dir:
        log_dir = pathlib.Path(training_config.log_dir)
        existing_logs = sorted(path.parent for path in log_dir.glob(f"period_*/{PREFERENCE_PAIRS_FILE}"))
        if existing_logs:
            raise ValueError(
                f"Found the logs of {len(existing_logs)} training period(s) in {log_dir} "
                f"(e.g. {existing_logs[0]}), which this run would overwrite: move or delete them, "
                f"or set a different log_dir"
            )


def served_model_id(evo_config: Any, training_config: DPOTrainingConfig) -> Optional[str]:
    """The model the vLLM server serves to the evolution runner: the trained
    model if training is enabled, otherwise the local model used by the
    runner, if any.

    Raises:
        ValueError:
            If the models of the evolution configuration don't fit: one
            vLLM server serves a single model.
    """
    llm_model_ids = local_vllm_model_ids(evo_config.llm_models)
    model_ids = local_vllm_model_ids([
        *evo_config.llm_models,
        *(evo_config.meta_llm_models or []),
        *(evo_config.novelty_llm_models or []),
    ])

    if not training_config.evotune.training_enabled:
        if len(model_ids) > 1:
            raise ValueError(
                f"The evolution configuration uses several local models ({', '.join(sorted(model_ids))}), "
                f"but a single vLLM server is started, which serves one model"
            )
        return next(iter(model_ids), None)

    model_id = training_config.model_id
    if model_id not in llm_model_ids:
        raise ValueError(
            f"The trained model id was {model_id}, but it was not found "
            f"in the list of model names (as local-{model_id})"
        )
    if other_ids := model_ids - {model_id}:
        raise ValueError(
            f"The evolution configuration uses local models other than the trained model {model_id} "
            f"({', '.join(sorted(other_ids))}), but the vLLM server only serves the trained model"
        )
    return model_id