"""Utilities.

The names below are imported on first use, not with the package, so that its
light modules load without pandas and Hydra.
"""

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "load_programs_to_df": ".load_df",
    "get_path_to_best_node": ".load_df",
    "store_best_path": ".load_df",
    "parse_time_to_seconds": ".general",
    "load_results": ".general",
    "build_cfgs_from_python": ".utils_hydra",
    "add_evolve_markers": ".utils_hydra",
    "chdir_to_function_dir": ".utils_hydra",
    "wrap_object": ".utils_hydra",
    "load_hydra_config": ".utils_hydra",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value


if TYPE_CHECKING:
    from .general import load_results, parse_time_to_seconds
    from .load_df import get_path_to_best_node, load_programs_to_df, store_best_path
    from .utils_hydra import (
        add_evolve_markers,
        build_cfgs_from_python,
        chdir_to_function_dir,
        load_hydra_config,
        wrap_object,
    )
