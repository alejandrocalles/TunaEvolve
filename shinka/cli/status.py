"""`tuna_status`: the state of a run, from its newest database snapshot.

    uv run tuna_status <run_dir> [--watch SECONDS] [--json]

It reads only snapshots (see `shinka.database.snapshots`), never the live
database, so it works from any machine that sees the run's output folder.
"""

import argparse
import json
import math
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from shinka.cli.runs import Run, RunError, no_snapshot_message, strict_json
from shinka.core.provenance import MODEL_CHECKPOINT_METADATA_KEY
from shinka.core.run_safety import (
    COST_KEYS,
    FINGERPRINT_METADATA_KEY,
    ISLAND_COPY_KEY,
    STOP_FILES,
    program_cost,
)
from shinka.database.evaluation import EVALUATION_METADATA_KEY, STATUS_OK, evaluation_status
from shinka.database.program_fields import checkpoint_period, is_island_copy, parse_json
from shinka.database.snapshots import open_snapshot, snapshot_time

LAST_PROGRAMS_PER_MODEL = 40
LAST_PROGRAMS_FOR_FAILURES = 100

# The metadata read from each program: only these keys, extracted by SQLite,
# rather than the whole metadata with its conversation
_METADATA_KEYS = (
    ISLAND_COPY_KEY,
    "model_name",
    "num_applied",
    EVALUATION_METADATA_KEY,
    MODEL_CHECKPOINT_METADATA_KEY,
    *COST_KEYS,
)


class _Program:
    __slots__ = ("id", "generation", "correct", "score", "metadata")

    def __init__(self, row: sqlite3.Row):
        self.id = row["id"]
        self.generation = row["generation"]
        self.correct = bool(row["correct"])
        self.score = _finite(row["combined_score"])
        if row["light"]:
            values = json.loads(row["light"])
        else:
            # metadata SQLite can't read, e.g. with NaN (which `json.dumps`
            # writes): parsed as the runner and `tuna_export` parse it
            metadata = parse_json(row["unreadable"], {})
            metadata = metadata if isinstance(metadata, dict) else {}
            values = [metadata.get(key) for key in _METADATA_KEYS]
        self.metadata = {key: value for key, value in zip(_METADATA_KEYS, values) if value is not None}


def _finite(value: Any) -> Optional[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def read_programs(connection: sqlite3.Connection) -> List[_Program]:
    """Every program of the database, in the order they were added.

    SQLite extracts the metadata needed (`_METADATA_KEYS`) from each program.
    The metadata it can't read as JSON (e.g. with NaN, depending on the version
    of SQLite) is returned whole, as `unreadable`, and parsed in Python."""
    paths = ", ".join("?" for _ in _METADATA_KEYS)
    query = (
        "SELECT id, generation, correct, combined_score, "
        f"CASE WHEN json_valid(metadata) THEN json_extract(metadata, {paths}) END AS light, "
        "CASE WHEN json_valid(metadata) THEN NULL ELSE metadata END AS unreadable "
        "FROM programs ORDER BY rowid"
    )
    return [_Program(row) for row in connection.execute(query, [f"$.{key}" for key in _METADATA_KEYS])]


def _metadata_value(connection: sqlite3.Connection, key: str) -> Optional[sqlite3.Row]:
    try:
        return connection.execute("SELECT value FROM metadata_store WHERE key = ?", (key,)).fetchone()
    except sqlite3.OperationalError:  # no metadata table
        return None


def completed_generations(
    programs_per_generation: Dict[int, int],
    first_generation: int,
    num_islands: Optional[int],
    num_branches_per_generation: Optional[int],
    all_branches: bool,
) -> Optional[int]:
    """The number of generations completed, as the runner counts them: from 0
    up to the first one that isn't complete.

    For `TunaEvolutionRunner` (`all_branches`: the database has a run
    fingerprint stamp), a generation is complete once
    it has all its programs (`num_islands` for generation 0, one per branch
    after), and those below `first_generation`, left by an earlier process,
    count as complete. For `EvolutionRunner`, once it has one program.
    `None` if the settings needed are unknown.
    """
    if not programs_per_generation:
        return 0
    if all_branches and (num_islands is None or num_branches_per_generation is None):
        return None
    completed = 0
    for generation in range(max(programs_per_generation) + 1):
        found = programs_per_generation.get(generation, 0)
        if all_branches:
            expected = num_islands if generation == 0 else num_branches_per_generation
            done = generation < first_generation or found == expected
        else:
            done = found > 0
        if not done:
            break
        completed = generation + 1
    return completed


def collect_status(run: Run, snapshot: Path, now: Optional[datetime] = None) -> Dict[str, Any]:
    """The state of `run` in `snapshot`, as plain data (what `--json` prints)."""
    now = now or datetime.now(timezone.utc)
    settings = run.settings
    launch = run.last_launch
    taken_at = snapshot_time(snapshot)

    connection = open_snapshot(snapshot)
    try:
        programs = read_programs(connection)
        best_id_row = _metadata_value(connection, "best_program_id")
        # `TunaEvolutionRunner` stamps a run fingerprint, `null` if there is
        # none, in every database it starts or resumes; `EvolutionRunner` never does
        is_tuna_run = _metadata_value(connection, FINGERPRINT_METADATA_KEY) is not None
        best = _best_program(connection, programs, best_id_row["value"] if best_id_row else None)
    finally:
        connection.close()

    per_generation: Dict[int, int] = {}
    for program in programs:
        per_generation[program.generation] = per_generation.get(program.generation, 0) + 1
    # the copies of the initial program on the other islands are no programs of their own
    own = [program for program in programs if not is_island_copy(program.metadata)]

    first_generation = launch.get("first_generation", 0) if launch else 0

    return strict_json({
        "run": str(run.run_dir),
        "snapshot": {
            "path": str(snapshot),
            "time": taken_at.isoformat() if taken_at else None,
            "age_seconds": round((now - taken_at).total_seconds()) if taken_at else None,
            "interval_minutes": settings.snapshot_interval_minutes,
        },
        "generations": {
            "completed": completed_generations(
                per_generation,
                first_generation if isinstance(first_generation, int) else 0,
                settings.num_islands,
                settings.num_branches_per_generation,
                all_branches=is_tuna_run,
            ),
            "newest": max(per_generation) if per_generation else None,
            "total": settings.num_generations,
        },
        "launch": None if launch is None else {
            "index": launch.get("launch"),
            "first_generation": launch.get("first_generation"),
            "resumed": launch.get("resumed"),
            "time": launch.get("time"),
            "host": launch.get("host"),
            "code_version": launch.get("code_version"),
        },
        "programs": {
            "evaluated": len(own),
            "correct": sum(program.correct for program in own),
        },
        "best": best,
        "cost": {
            "estimated": round(sum(program_cost(program.metadata) for program in programs), 4),
            "max_api_cost": settings.max_api_cost,
        },
        "model_checkpoint": _newest_checkpoint(own),
        "models": _per_model(own),
        "failed_evaluations": _failed_evaluations(own),
        "stop": _stop(run),
    })


def _best_program(
    connection: sqlite3.Connection, programs: List[_Program], tracked_id: Optional[str]
) -> Optional[Dict[str, Any]]:
    """The best program as `ProgramDatabase.get_best_program` defines it: the
    one the runner tracks, if it is correct, or else the correct program with
    the highest `combined_score`."""
    by_id = {program.id: program for program in programs}
    best = by_id.get(tracked_id) if tracked_id else None
    if best is None or not best.correct:
        scored = [program for program in programs if program.correct and program.score is not None]
        best = max(scored, key=lambda program: program.score) if scored else None
    if best is None:
        return None
    row = connection.execute("SELECT public_metrics FROM programs WHERE id = ?", (best.id,)).fetchone()
    try:
        metrics = json.loads(row["public_metrics"]) if row and row["public_metrics"] else {}
    except ValueError:
        metrics = {}
    return {
        "program_id": best.id,
        "generation": best.generation,
        "combined_score": best.score,
        "public_metrics": metrics if isinstance(metrics, dict) else {},
    }


def _newest_checkpoint(programs: List[_Program]) -> Optional[Dict[str, Any]]:
    """The weights of the local model in the newest program it wrote."""
    for program in reversed(programs):
        checkpoint = program.metadata.get(MODEL_CHECKPOINT_METADATA_KEY)
        if isinstance(checkpoint, dict):
            return {"period": checkpoint_period(program.metadata), "path": checkpoint.get("path")}
    return None


def _per_model(programs: List[_Program]) -> List[Dict[str, Any]]:
    """For each model, over its newest `LAST_PROGRAMS_PER_MODEL` programs: how
    many had a patch applied, how many are correct, and their mean score."""
    newest: Dict[str, List[_Program]] = {}
    for program in reversed(programs):
        model = program.metadata.get("model_name")
        if not isinstance(model, str):
            continue  # the initial program
        if len(newest.setdefault(model, [])) < LAST_PROGRAMS_PER_MODEL:
            newest[model].append(program)
    rows = []
    for model, model_programs in newest.items():
        scores = [program.score for program in model_programs if program.correct and program.score is not None]
        applied = [program.metadata.get("num_applied") for program in model_programs]
        rows.append({
            "model": model,
            "programs": len(model_programs),
            "applied": sum(1 for value in applied if isinstance(value, (int, float)) and value > 0),
            "correct": sum(program.correct for program in model_programs),
            "mean_score": sum(scores) / len(scores) if scores else None,
        })
    return sorted(rows, key=lambda row: row["model"])


def _failed_evaluations(programs: List[_Program]) -> Dict[str, Any]:
    window = programs[-LAST_PROGRAMS_FOR_FAILURES:]
    by_status: Dict[str, int] = {}
    for program in window:
        status = evaluation_status(program.metadata)
        if status is not None and status != STATUS_OK:
            by_status[status] = by_status.get(status, 0) + 1
    return {
        "programs": len(window),
        "by_status": dict(sorted(by_status.items(), key=lambda item: (-item[1], item[0]))),
    }


def _stop(run: Run) -> Optional[Dict[str, Any]]:
    """The early stop recorded in the run's folder, if any. A stop recorded
    before the last launch is from an earlier process (a resumed run keeps
    the file)."""
    launch_time = _parse_time((run.last_launch or {}).get("time"))
    for reason, name in STOP_FILES.items():
        path = run.run_dir / name
        if not path.is_file():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = {}
        written = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
        return {
            "reason": record.get("reason", reason) if isinstance(record, dict) else reason,
            "message": record.get("message") if isinstance(record, dict) else None,
            "file": name,
            "before_last_launch": launch_time is not None and written < launch_time,
        }
    return None


def _parse_time(text: Any) -> Optional[datetime]:
    try:
        parsed = datetime.fromisoformat(text)
    except (TypeError, ValueError):
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)


# ==============================================================================
#       Text
# ==============================================================================

def _age(seconds: Optional[float]) -> str:
    if seconds is None:
        return "unknown age"
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds} s ago"
    minutes = seconds // 60
    if minutes < 120:
        return f"{minutes} min ago"
    hours = minutes // 60
    if hours < 48:
        return f"{hours} h {minutes % 60} min ago"
    return f"{hours // 24} days ago"


def _value(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _money(value: float) -> str:
    return f"${value:.2f}"


def format_status(status: Dict[str, Any]) -> str:
    lines = []

    def line(label: str, text: str) -> None:
        lines.append(f"{label:<10}{text}")

    line("Run", status["run"])

    snapshot = status["snapshot"]
    taken = _parse_time(snapshot["time"])
    when = taken.strftime("%Y-%m-%d %H:%M UTC") if taken else Path(snapshot["path"]).name
    details = [_age(snapshot["age_seconds"])]
    if snapshot["interval_minutes"] is not None:
        details.append(f"every {snapshot['interval_minutes']:g} min")
    line("Snapshot", f"{when} ({', '.join(details)})")

    generations = status["generations"]
    if generations["completed"] is not None:
        progress = f"{generations['completed']} of {generations['total'] or '?'} generations completed"
    elif generations["newest"] is not None:
        progress = f"newest generation {generations['newest']} of {generations['total'] or '?'}"
    else:
        progress = "no program yet"
    launch = status["launch"]
    if launch is None:
        progress += ", no launch record"
    else:
        progress += f", launch {launch['index']}"
        if launch["resumed"]:
            progress += f" (resumed at generation {launch['first_generation']})"
    line("Progress", progress)

    programs = status["programs"]
    line("Programs", f"{programs['evaluated']} evaluated, {programs['correct']} correct")

    best = status["best"]
    if best is None:
        line("Best", "no correct program yet")
    else:
        parts = [
            f"{_value(best['combined_score'])} at generation {best['generation']} ({str(best['program_id'])[:8]})"
        ]
        parts += [
            f"{key} {_value(value)}"
            for key, value in best["public_metrics"].items()
            if isinstance(value, (int, float, str, bool)) and len(str(value)) <= 40
        ]
        line("Best", ", ".join(parts))

    cost = status["cost"]
    cap = cost["max_api_cost"]
    line("Cost", f"{_money(cost['estimated'])} of {_money(cap)}" if cap is not None else f"{_money(cost['estimated'])} (no cap)")

    checkpoint = status["model_checkpoint"]
    if checkpoint is not None:
        period = checkpoint["period"]
        # `None`: untrained weights, in a run started before they were stamped 0
        line("Period", "untrained weights" if period is None else f"{period} (untrained weights)" if period == 0 else str(period))

    stop = status["stop"]
    if stop is not None:
        text = f"{stop['reason']} ({stop['file']})"
        if stop["message"]:
            text += f": {stop['message']}"
        if stop["before_last_launch"]:
            text += " [before the last launch]"
        line("Stopped", text)

    models = status["models"]
    if models:
        width = max(32, *(len(row["model"]) + 4 for row in models))
        label = f"Last {LAST_PROGRAMS_PER_MODEL} programs per model"
        lines.append("")
        lines.append(f"{label:<{width}}programs  applied  correct  mean score")
        for row in models:
            mean = f"{row['mean_score']:.3f}" if row["mean_score"] is not None else "-"
            lines.append(
                f"{'  ' + row['model']:<{width}}{row['programs']:>8} {row['applied']:>8} {row['correct']:>8} {mean:>11}"
            )

    failures = status["failed_evaluations"]
    if failures["programs"]:
        counts = ", ".join(f"{name} {count}" for name, count in failures["by_status"].items()) or "none"
        label = f"Failed evaluations, last {failures['programs']}"
        lines.append("")
        lines.append(f"{label:<32}{counts}")
    return "\n".join(lines)


# ==============================================================================
#       Command
# ==============================================================================

def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tuna_status",
        description="The state of a run, from its newest database snapshot "
        "(db_config.snapshot_interval_minutes). Never reads the live database.",
    )
    parser.add_argument("run_dir", type=Path, help="the run's output folder")
    parser.add_argument("--watch", type=float, metavar="SECONDS", help="print the state again every SECONDS")
    parser.add_argument("--json", action="store_true", help="print the state as one JSON object")
    return parser


def _print_once(run_dir: Path, as_json: bool, watching: bool) -> int:
    try:
        run = Run.read(run_dir)
    except RunError as error:
        print(error, file=sys.stderr)
        return 2
    snapshot = run.newest_snapshot()
    if snapshot is None:
        print(no_snapshot_message(run.snapshot_folder, "tuna_status"), file=sys.stderr)
        return 1
    try:
        status = collect_status(run, snapshot)
    except sqlite3.Error as error:
        print(f"Could not read the snapshot {snapshot}: {error}", file=sys.stderr)
        return 1
    if as_json:
        print(json.dumps(status, indent=None if watching else 2, allow_nan=False), flush=True)
    else:
        print(format_status(status), flush=True)
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.watch is None:
        return _print_once(args.run_dir, args.json, watching=False)
    if not args.watch > 0:
        print("--watch takes a positive number of seconds", file=sys.stderr)
        return 2
    clear = sys.stdout.isatty() and not args.json
    try:
        while True:
            if clear:
                print("\033[2J\033[H", end="")
            code = _print_once(args.run_dir, args.json, watching=True)
            if code == 2:
                return code
            if not args.json:
                print()
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
