"""The evolution runners and their parts.

The names below are imported on first use, not with the package: the modules
of `shinka.core` that need none of them (e.g. `run_safety` and `provenance`,
which `tuna_status` and `tuna_export` use) then load without the runners and
the LLM clients.
"""

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "EvolutionRunner": ".runner",
    "TunaEvolutionRunner": ".runner",
    "EvolutionConfig": ".runner",
    "PromptSampler": ".sampler",
    "MetaSummarizer": ".summarizer",
    "NoveltyJudge": ".novelty_judge",
    "run_shinka_eval": ".wrap_eval",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


if TYPE_CHECKING:
    from .novelty_judge import NoveltyJudge
    from .runner import EvolutionConfig, EvolutionRunner, TunaEvolutionRunner
    from .sampler import PromptSampler
    from .summarizer import MetaSummarizer
    from .wrap_eval import run_shinka_eval
