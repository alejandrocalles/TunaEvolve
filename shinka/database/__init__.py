"""The database of programs.

The names below are imported on first use, not with the package, so that its
light modules (e.g. `evaluation`, `snapshots`, `program_fields`) load without
the database and its embedding client.
"""

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "ProgramDatabase": ".dbase",
    "Program": ".dbase",
    "DatabaseConfig": ".dbase",
    "EvaluationOutcome": ".evaluation",
    "classify_evaluation": ".evaluation",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


if TYPE_CHECKING:
    from .dbase import DatabaseConfig, Program, ProgramDatabase
    from .evaluation import EvaluationOutcome, classify_evaluation
