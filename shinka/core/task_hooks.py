"""Optional hooks of a task: Python callables named by `_target_` in the task
config, like `evaluate_function`. Their other keys are passed as keyword
arguments.

- `launch_validation_hook`: called once at launch, before anything starts. It
  refuses the launch by raising an exception. Its return value is ignored.
- `task_msg_builder`: called once at launch, after the launch validation. It
  returns the task's system message, in place of `evo_config.task_sys_msg`.
- `post_evaluation_hook`: called after each evaluated program is added to the
  database, with the keyword arguments `program` (a copy of the stored program)
  and `results_dir` (the folder of its evaluation results). It only observes
  the run: what it does to its copy isn't stored, and an exception it raises is
  logged and otherwise ignored. It runs in the runner's process and blocks it,
  so it should be quick.
"""

import copy
import logging
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

import hydra
from omegaconf import DictConfig

from shinka.database import Program

logger = logging.getLogger(__name__)

LAUNCH_VALIDATION_HOOK = "launch_validation_hook"
TASK_MSG_BUILDER = "task_msg_builder"
POST_EVALUATION_HOOK = "post_evaluation_hook"


class PostEvaluationHook(Protocol):
    def __call__(self, *, program: Program, results_dir: Path) -> None: ...


def _bind(cfg: DictConfig, key: str) -> Optional[Callable[..., Any]]:
    """The hook `key` of the task with its configured arguments bound, or
    `None`. It's called here rather than by Hydra, which would wrap the
    exceptions it raises."""
    hook_cfg = cfg.get(key)
    if hook_cfg is None:
        return None
    return hydra.utils.instantiate(hook_cfg, _partial_=True)


def validate_launch(cfg: DictConfig) -> None:
    """Calls the task's launch validation hook, if it has one."""
    hook = _bind(cfg, LAUNCH_VALIDATION_HOOK)
    if hook is not None:
        hook()


def build_task_sys_msg(cfg: DictConfig) -> Optional[str]:
    """The system message built by the task's `task_msg_builder`, or `None`
    if it has none.

    Raises:
        ValueError: if the task also sets `evo_config.task_sys_msg`, or if the
            builder doesn't return a non-empty string.
    """
    builder = _bind(cfg, TASK_MSG_BUILDER)
    if builder is None:
        return None
    if cfg.evo_config.get("task_sys_msg") is not None:
        raise ValueError(
            f"The task sets both `{TASK_MSG_BUILDER}` and `evo_config.task_sys_msg`: "
            "set `evo_config.task_sys_msg: null` to use the builder."
        )
    task_sys_msg = builder()
    if not isinstance(task_sys_msg, str) or not task_sys_msg.strip():
        raise ValueError(f"`{TASK_MSG_BUILDER}` must return a non-empty string, got {task_sys_msg!r:.200}")
    return task_sys_msg


def make_post_evaluation_hook(cfg: DictConfig) -> Optional[PostEvaluationHook]:
    """The task's post-evaluation hook, with its configured arguments bound,
    or `None` if it has none."""
    return _bind(cfg, POST_EVALUATION_HOOK)


def run_post_evaluation_hook(
    hook: Optional[PostEvaluationHook], program: Program, results_dir: str | Path
) -> None:
    """Calls `hook` on a copy of `program`, logging any exception it raises."""
    if hook is None:
        return
    try:
        hook(program=copy.deepcopy(program), results_dir=Path(results_dir))
    except Exception:
        logger.warning(f"The post-evaluation hook failed on program {program.id}", exc_info=True)
