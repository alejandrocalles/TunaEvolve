"""What `tuna_status` and `tuna_export` read from a run's output folder: its
launch records, the settings of its last launch, and its snapshots."""

import json
import math
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from shinka.core.provenance import LAUNCHES_FILE
from shinka.database.snapshots import newest_snapshot, snapshot_folder

# The evolution, job and database configurations as the runner received them,
# defaults included, rewritten by both runners at every launch, whatever the
# entry point (see `_save_experiment_config` in `shinka/core/runner.py`)
EXPERIMENT_CONFIG_FILE = "experiment_config.yaml"


class RunError(Exception):
    """The run can't be read: the message says why, for the user."""


def no_snapshot_message(folder: Path, command: str) -> str:
    return (
        f"No database snapshot in {folder}: {command} reads snapshots only.\n"
        "Enable them with db_config.snapshot_interval_minutes=<minutes>."
    )


@dataclass
class RunSettings:
    """The settings of a run's last launch that the commands need (`None`
    when unknown)."""

    num_generations: Optional[int] = None
    num_islands: Optional[int] = None
    num_branches_per_generation: Optional[int] = None
    max_api_cost: Optional[float] = None
    snapshot_interval_minutes: Optional[float] = None
    snapshot_dir: Optional[str] = None
    source: Optional[Path] = None


@dataclass
class Run:
    run_dir: Path
    launches: List[Dict[str, Any]] = field(default_factory=list)
    settings: RunSettings = field(default_factory=RunSettings)

    @classmethod
    def read(cls, run_dir: Path) -> "Run":
        run_dir = Path(run_dir)
        if not run_dir.is_dir():
            raise RunError(f"No run folder at {run_dir}")
        return cls(run_dir=run_dir, launches=read_launches(run_dir), settings=read_settings(run_dir))

    @property
    def last_launch(self) -> Optional[Dict[str, Any]]:
        return self.launches[-1] if self.launches else None

    @property
    def snapshot_folder(self) -> Path:
        return snapshot_folder(self.run_dir, self.settings.snapshot_dir)

    def newest_snapshot(self) -> Optional[Path]:
        return newest_snapshot(self.snapshot_folder)

    def launch_of(self, generation: Optional[int]) -> Optional[int]:
        """The launch that produced the programs of `generation`: the last one
        that started at or before it (a launch runs the generations from its
        `first_generation` on)."""
        if generation is None:
            return None
        launch = None
        for record in self.launches:
            first = record.get("first_generation")
            if isinstance(first, int) and first <= generation:
                launch = record.get("launch")
        return launch


def read_launches(run_dir: Path) -> List[Dict[str, Any]]:
    """The records of `run_launches.jsonl`, without lines that aren't JSON
    objects (e.g. one cut off by a crash)."""
    path = run_dir / LAUNCHES_FILE
    if not path.is_file():
        return []
    records = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            record = json.loads(line)
        except ValueError:
            continue
        if isinstance(record, dict):
            records.append(record)
    return records


class _LenientLoader(yaml.SafeLoader):
    """A safe loader for the files written with `yaml.dump`, like
    `experiment_config.yaml`: tuples are read as lists, and other Python
    objects (e.g. a model-selection strategy) as `None`."""


_LenientLoader.add_constructor(
    "tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node, deep=True)
)
_LenientLoader.add_multi_constructor("", lambda loader, suffix, node: None)


def _load_yaml(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = yaml.load(path.read_text(encoding="utf-8"), Loader=_LenientLoader)
    except (OSError, yaml.YAMLError):
        return None
    return data if isinstance(data, dict) else None


def read_settings(run_dir: Path) -> RunSettings:
    """The settings of the last launch, from `experiment_config.yaml`: the
    values the runner used, defaults included (the launch's resolved
    configuration, `launches/<NNN>/config.yaml`, only has the keys set in the
    YAML files, and only exists when the entry point passes it). All `None`
    without the file."""
    path = run_dir / EXPERIMENT_CONFIG_FILE
    config = _load_yaml(path) if path.is_file() else None
    if config is not None:
        return _settings(config.get("evolution_config"), config.get("database_config"), path)
    return RunSettings()


def _settings(evo_config: Any, db_config: Any, source: Path) -> RunSettings:
    evo_config = evo_config if isinstance(evo_config, dict) else {}
    db_config = db_config if isinstance(db_config, dict) else {}

    def number(mapping: Dict[str, Any], key: str, kind: Any) -> Any:
        value = mapping.get(key)
        return value if isinstance(value, kind) and not isinstance(value, bool) else None

    snapshot_dir = db_config.get("snapshot_dir")
    return RunSettings(
        num_generations=number(evo_config, "num_generations", int),
        num_islands=number(db_config, "num_islands", int),
        num_branches_per_generation=number(evo_config, "num_branches_per_generation", int),
        max_api_cost=number(evo_config, "max_api_cost", (int, float)),
        snapshot_interval_minutes=number(db_config, "snapshot_interval_minutes", (int, float)),
        snapshot_dir=str(snapshot_dir) if snapshot_dir else None,
        source=source,
    )


def strict_json(value: Any) -> Any:
    """`value` as strict JSON: infinite and NaN numbers (e.g. in metrics)
    become `None`."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): strict_json(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [strict_json(item) for item in value]
    return value


def open_database(path: Path) -> sqlite3.Connection:
    """A read-only connection to a database that may be in use (not a
    snapshot: see `shinka.database.snapshots.open_snapshot`)."""
    connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def table_columns(connection: sqlite3.Connection, table: str) -> List[str]:
    return [row[1] for row in connection.execute(f"PRAGMA table_info({table})")]
