"""Safeguards for unattended runs (see `TunaEvolutionRunner`).

- A cost cap (`max_api_cost`): the estimated API cost of a run, kept across
  restarts, stops the run from starting new generations once it reaches the cap.
- A circuit breaker (`max_failed_generations`): a run stops after this many
  completed generations in a row without a correct program, the pattern of a
  wrong key, an unreachable model or a broken harness.
- A run fingerprint (`run_fingerprint`): what defines the scores of a run,
  stamped into its database, so that a run is never resumed with a different
  objective, target or evaluation budget by mistake.

Each early stop writes a small record file to the results directory, saying
why the run ended.
"""

import json
import math
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

# The cost entries of a program's metadata: every LLM query of its patch job
# (failed attempts included), its embeddings, its novelty checks and the
# meta-recommendation update it triggered, if any.
COST_KEYS = ("api_costs", "embed_cost", "novelty_cost", "meta_cost")

# The kinds of costs charged to a `CostLedger`
COST_KINDS = ("api", "embedding", "novelty", "meta")

# The metadata key of the copies of the initial program on the other islands:
# they repeat the metadata, costs included, of the program they copy.
ISLAND_COPY_KEY = "_is_island_copy"

FINGERPRINT_METADATA_KEY = "run_fingerprint"

BUDGET_STOP_FILE = "budget_stop.json"
BREAKER_STOP_FILE = "breaker_stop.json"
STOP_FILES = {"api_budget": BUDGET_STOP_FILE, "circuit_breaker": BREAKER_STOP_FILE}


def _as_cost(value: Any) -> float:
    """`value` as a cost: 0.0 unless it is a finite, positive number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    value = float(value)
    return value if math.isfinite(value) and value > 0 else 0.0


def program_cost(metadata: Optional[Dict[str, Any]]) -> float:
    """Everything one program cost, from its metadata (missing or malformed
    entries count as 0). The copy of a program on another island costs nothing."""
    metadata = metadata or {}
    if metadata.get(ISLAND_COPY_KEY):
        return 0.0
    return sum(_as_cost(metadata.get(key)) for key in COST_KEYS)


def cost_of_programs(metadata_texts: Iterable[Optional[str]]) -> float:
    """The total cost of programs, from their metadata as stored in the database (JSON)."""
    total = 0.0
    for text in metadata_texts:
        try:
            metadata = json.loads(text) if text else {}
        except (TypeError, ValueError):
            continue
        if isinstance(metadata, dict):
            total += program_cost(metadata)
    return total


class CostLedger:
    """The estimated API cost of a run, against an optional cap.

    The total is the cost spent by earlier processes of the run (rebuilt once
    from the database, when the run starts) plus every cost charged since. A
    cost is charged once, where it is spent (an LLM query, an embedding, a
    novelty check, a meta-recommendation update), never when the program it
    belongs to is added to the database: the database only keeps the record
    the total is rebuilt from after a restart.

    Costs are estimates from token counts (see `shinka/llm/models/pricing.py`):
    the provider's invoice is the authority, so keep a margin.
    """

    def __init__(self, max_cost: Optional[float] = None, spent_before: float = 0.0):
        if max_cost is not None and not max_cost > 0:
            raise ValueError(f"max_api_cost must be positive, got {max_cost}")
        self.max_cost = max_cost
        self.spent_before = _as_cost(spent_before)
        self.spent_by_kind: Dict[str, float] = {kind: 0.0 for kind in COST_KINDS}

    def charge(self, kind: str, amount: Any) -> None:
        """Adds a cost of a kind of `COST_KINDS` (an invalid amount counts as 0)."""
        if kind not in self.spent_by_kind:
            raise ValueError(f"Unknown cost kind {kind!r}, expected one of {COST_KINDS}")
        self.spent_by_kind[kind] += _as_cost(amount)

    @property
    def spent_this_process(self) -> float:
        return sum(self.spent_by_kind.values())

    @property
    def total(self) -> float:
        return self.spent_before + self.spent_this_process

    def exhausted(self) -> bool:
        return self.max_cost is not None and self.total >= self.max_cost

    def snapshot(self) -> Dict[str, Any]:
        return {
            "spent": round(self.total, 4),
            "spent_before_this_process": round(self.spent_before, 4),
            "spent_this_process_by_kind": {k: round(v, 4) for k, v in self.spent_by_kind.items()},
            "max_api_cost": self.max_cost,
        }


def failed_generations_streak(correct_newest_first: Sequence[bool]) -> int:
    """The number of generations in a row, from the newest, without a correct program."""
    streak = 0
    for has_correct in correct_newest_first:
        if has_correct:
            break
        streak += 1
    return streak


def to_plain(value: Any) -> Any:
    """`value` with any OmegaConf container (as Hydra passes nested configs)
    turned into plain dicts and lists."""
    try:
        from omegaconf import OmegaConf
    except ImportError:  # pragma: no cover - Hydra always brings OmegaConf
        return value
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value


def normalize_fingerprint(fingerprint: Any) -> Optional[Dict[str, Any]]:
    """A run fingerprint as plain JSON data (`None` if there is none)."""
    fingerprint = to_plain(fingerprint)
    if fingerprint is None:
        return None
    if not isinstance(fingerprint, dict):
        raise ValueError(f"run_fingerprint must be a mapping, got {type(fingerprint).__name__}")
    try:
        return json.loads(json.dumps(fingerprint, sort_keys=True))
    except (TypeError, ValueError) as error:
        raise ValueError(f"run_fingerprint must hold JSON values only: {error}") from error


def dump_fingerprint(fingerprint: Optional[Dict[str, Any]]) -> Optional[str]:
    return None if fingerprint is None else json.dumps(fingerprint, sort_keys=True)


def fingerprint_differences(stored: Optional[Dict[str, Any]], current: Optional[Dict[str, Any]]) -> List[str]:
    """How the fingerprint of the configuration differs from the one stamped in
    the database, one line per difference (empty if they are the same)."""
    if stored == current:
        return []
    if current is None:
        return ["the configuration declares no run_fingerprint, but the database has one"]
    if stored is None:
        return ["the database has no run_fingerprint"]
    missing = object()
    differences = []
    for key in sorted(set(stored) | set(current)):
        before, after = stored.get(key, missing), current.get(key, missing)
        if before == after:
            continue
        before_text = "(absent)" if before is missing else json.dumps(before)
        after_text = "(absent)" if after is missing else json.dumps(after)
        differences.append(f"{key}: {before_text} in the database, {after_text} in the configuration")
    return differences


class RunFingerprintMismatch(ValueError):
    """The run fingerprint of the configuration differs from the database's."""


def write_json_record(path: Path, payload: Dict[str, Any]) -> None:
    """Writes a small JSON record through a temporary file and a rename, so it
    is never half-written."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def stop_record(reason: str, message: str, **details: Any) -> Dict[str, Any]:
    return {
        "reason": reason,
        "message": message,
        "time": datetime.now().isoformat(timespec="seconds"),
        **details,
    }


def replace_with_copy(source: Path, target: Path) -> None:
    """Replaces the folder `target` with a copy of the folder `source`.

    The copy is made in a staging folder beside `target` and then renamed, so
    a crash never leaves `target` half-copied: at any time, `target` is either
    the old folder, the complete new one, or (only between the two renames)
    missing, with the old one kept aside, which the next call puts back first.
    """
    staging = target.with_name(f".{target.name}.staging")
    previous = target.with_name(f".{target.name}.previous")

    # recover from a crash of an earlier call
    if not target.exists() and previous.exists():
        previous.rename(target)
    shutil.rmtree(staging, ignore_errors=True)
    shutil.rmtree(previous, ignore_errors=True)

    shutil.copytree(source, staging)
    if target.exists():
        target.rename(previous)
    staging.rename(target)
    shutil.rmtree(previous, ignore_errors=True)
