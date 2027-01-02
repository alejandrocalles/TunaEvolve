"""`tuna_export`: the programs of a run as JSON lines, for analysis.

    uv run tuna_export <run_dir> [--db PATH] [-o FILE] [--improvements] [--with-code]

One JSON object per program, in the order they were added, without the copies
of the initial program on the other islands. It reads the run's newest
database snapshot (see `shinka.database.snapshots`), or the database `--db`
names, e.g. that of a stopped run. Never point `--db` at the live database of
a running run from another machine: SQLite can't share a database in WAL mode
across machines.

The fields of a program are described in `program_record`. The code, the
embeddings, the logs of the evaluation, the private metrics and the full
texts of the conversation are left out (the code is included with
`--with-code`): they are in the database.
"""

import argparse
import json
import math
import os
import sqlite3
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Sequence, TextIO

from shinka.cli.runs import Run, RunError, no_snapshot_message, open_database, strict_json, table_columns
from shinka.core.run_safety import program_cost
from shinka.database.program_fields import (
    conversation_hashes,
    derived_fields,
    is_island_copy,
    parse_json,
    text_sha256,
)
from shinka.database.snapshots import open_snapshot

_COLUMNS = (
    "id", "parent_id", "generation", "branch_id", "island_idx", "timestamp",
    "correct", "combined_score", "public_metrics", "metadata", "code",
)


def program_record(row: Dict[str, Any], metadata: Dict[str, Any], run: Run, with_code: bool) -> Dict[str, Any]:
    """The exported fields of a program:

    - where it is in the search, and when it was added (`timestamp`, in
      seconds since the epoch): `program_id`, `parent_id`, `generation`,
      `branch_id`, `island_idx`, `timestamp`;
    - `launch`: the launch that evaluated it (see `Run.launch_of`);
    - how it was produced: `patch_type`, `patch_name`, `model_name`, and
      `period`, the training period of the local model's weights;
    - its evaluation: `correct`, `combined_score`, `public_metrics`, and
      `evaluation` (`status` and `error`, see `shinka.database.evaluation`);
    - `cost`: everything it cost (`shinka.core.run_safety.program_cost`);
    - hashes (SHA-256): `code_sha256`, and those of its conversation
      (`shinka.database.program_fields.conversation_hashes`);
    - `code`, with `with_code`.
    """
    fields = derived_fields(metadata)
    public_metrics = parse_json(row.get("public_metrics"), {})
    record = {
        "program_id": row.get("id"),
        "parent_id": row.get("parent_id"),
        "generation": row.get("generation"),
        "branch_id": row.get("branch_id"),
        "island_idx": row.get("island_idx"),
        "timestamp": row.get("timestamp"),
        "launch": run.launch_of(row.get("generation")),
        "patch_type": metadata.get("patch_type"),
        "patch_name": metadata.get("patch_name"),
        "model_name": metadata.get("model_name"),
        "period": fields["period"],
        "correct": bool(row.get("correct")),
        "combined_score": row.get("combined_score"),
        "public_metrics": public_metrics if isinstance(public_metrics, dict) else {},
        "evaluation": {"status": fields["evaluation_status"], "error": fields["evaluation_error"]},
        "cost": program_cost(metadata),
        "code_sha256": text_sha256(row.get("code")),
        **conversation_hashes(metadata),
    }
    if with_code:
        record["code"] = row.get("code")
    return strict_json(record)


def export_records(
    connection: sqlite3.Connection, run: Run, improvements: bool = False, with_code: bool = False
) -> Iterator[Dict[str, Any]]:
    """The records of the programs of the database, in the order they were
    added. With `improvements`, only the programs that were the best so far
    when they were added: correct, and with a `combined_score` higher than
    every earlier one."""
    present = set(table_columns(connection, "programs"))
    columns = [name for name in _COLUMNS if name in present]
    best: Optional[float] = None
    for row in connection.execute(f"SELECT {', '.join(columns)} FROM programs ORDER BY rowid"):
        row = dict(row)
        metadata = parse_json(row.get("metadata"), {})
        metadata = metadata if isinstance(metadata, dict) else {}
        if is_island_copy(metadata):
            continue
        if improvements:
            score = row.get("combined_score")
            if (
                not row.get("correct")
                or not isinstance(score, (int, float))
                or not math.isfinite(score)
                or (best is not None and score <= best)
            ):
                continue
            best = score
        yield program_record(row, metadata, run, with_code)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tuna_export",
        description="The programs of a run as JSON lines, from its newest database snapshot "
        "(db_config.snapshot_interval_minutes) or the database --db names.",
    )
    parser.add_argument("run_dir", type=Path, help="the run's output folder")
    parser.add_argument(
        "--db", type=Path, metavar="PATH",
        help="read this database instead of the newest snapshot, e.g. that of a stopped run; "
        "never the live database of a running run from another machine",
    )
    parser.add_argument("-o", "--output", type=Path, metavar="FILE", help="write to FILE instead of standard output")
    parser.add_argument(
        "--improvements", action="store_true",
        help="only the programs that were the best so far when they were added",
    )
    parser.add_argument("--with-code", action="store_true", help="include the code of each program")
    return parser


def _write(records: Iterator[Dict[str, Any]], output: TextIO) -> int:
    count = 0
    for record in records:
        output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        count += 1
    return count


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    try:
        run = Run.read(args.run_dir)
    except RunError as error:
        print(error, file=sys.stderr)
        return 2

    if args.db is not None:
        if not args.db.is_file():
            print(f"No database at {args.db}", file=sys.stderr)
            return 2
        if Path(f"{args.db}-wal").exists():
            print(
                f"Warning: {args.db}-wal exists, so {args.db} may be the live database of a running run. "
                "Reading it is safe only on the machine that runs it: from other machines, export a "
                "snapshot (leave out --db).",
                file=sys.stderr,
            )
        source, connect = args.db, open_database
    else:
        source = run.newest_snapshot()
        if source is None:
            print(no_snapshot_message(run.snapshot_folder, "tuna_export"), file=sys.stderr)
            return 1
        connect = open_snapshot

    try:
        connection = connect(source)
    except sqlite3.Error as error:
        print(f"Could not open {source}: {error}", file=sys.stderr)
        return 1
    try:
        records = export_records(connection, run, improvements=args.improvements, with_code=args.with_code)
        if args.output is None:
            _write(records, sys.stdout)
            sys.stdout.flush()
        else:
            # written aside and renamed, so that an interrupted export leaves no partial file
            temporary = args.output.with_name(f".{args.output.name}.tmp")
            try:
                with open(temporary, "w", encoding="utf-8") as output:
                    count = _write(records, output)
                os.replace(temporary, args.output)
            finally:
                temporary.unlink(missing_ok=True)
            print(f"Exported {count} program(s) from {source} to {args.output}", file=sys.stderr)
    except sqlite3.Error as error:
        print(f"Could not read {source}: {error}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        # e.g. piped into `head`: stop quietly, without a second error when
        # Python flushes standard output at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        return 0
    finally:
        connection.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
