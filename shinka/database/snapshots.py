"""Snapshots of a run's database, for reading it from other machines.

A run's database is in WAL mode, which SQLite supports only when every process
that uses it is on the same machine: readers coordinate with the writer through
a shared-memory file (`-shm`), which doesn't work across machines, even on a
shared file system. So the runner, which owns the database, copies it at
intervals (`DatabaseConfig.snapshot_interval_minutes`) into files that never
change once written, and `tuna_status` and `tuna_export` read only those.

A snapshot is `evolution_db.<time>.sqlite` (the time of the copy, in UTC, e.g.
`evolution_db.20261231T140512Z.sqlite`), in `<results_dir>/snapshots/` by
default. It is:

- consistent: it is copied with the SQLite backup API in a single step, which
  reads one state of the database without blocking the runner's writes;
- self-contained: it uses the rollback journal, not WAL, so it is read without
  `-wal` or `-shm` files, with `open_snapshot` (`immutable=1`: no lock, no
  journal);
- never seen half-written: it is written under a temporary name and renamed
  once complete.

The newest `DatabaseConfig.snapshot_keep` snapshots are kept. A snapshot can
also restore a damaged database (see docs/tuna-evolve/troubleshooting.md).

This module loads quickly (no import of the runner or the database), for the
commands that read snapshots on a login node.
"""

import logging
import os
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, List, Optional, Union

logger = logging.getLogger(__name__)

SNAPSHOTS_DIR = "snapshots"
TIME_FORMAT = "%Y%m%dT%H%M%SZ"
_SNAPSHOT_NAME = re.compile(r"^evolution_db\.(\d{8}T\d{6}Z)\.sqlite$")
_TEMPORARY_PREFIX = ".evolution_db."

PathLike = Union[str, os.PathLike]


def snapshot_folder(results_dir: PathLike, snapshot_dir: Optional[PathLike] = None) -> Path:
    """The folder of a run's snapshots: `snapshot_dir`, relative to
    `results_dir` unless absolute, or `<results_dir>/snapshots`."""
    if snapshot_dir is None or str(snapshot_dir) == "":
        return Path(results_dir) / SNAPSHOTS_DIR
    return Path(results_dir) / Path(snapshot_dir)


def snapshot_name(taken_at: datetime) -> str:
    return f"evolution_db.{taken_at.astimezone(timezone.utc).strftime(TIME_FORMAT)}.sqlite"


def snapshot_time(path: PathLike) -> Optional[datetime]:
    """The time a snapshot was taken, from its name (`None` if it isn't one)."""
    match = _SNAPSHOT_NAME.match(Path(path).name)
    if match is None:
        return None
    return datetime.strptime(match.group(1), TIME_FORMAT).replace(tzinfo=timezone.utc)


def list_snapshots(folder: PathLike) -> List[Path]:
    """The snapshots in `folder`, oldest first."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if _SNAPSHOT_NAME.match(path.name) and path.is_file())


def newest_snapshot(folder: PathLike) -> Optional[Path]:
    snapshots = list_snapshots(folder)
    return snapshots[-1] if snapshots else None


def open_snapshot(path: PathLike) -> sqlite3.Connection:
    """A read-only connection to a snapshot. SQLite takes no lock and reads no
    journal (`immutable=1`), which is safe because a snapshot never changes."""
    connection = sqlite3.connect(f"{Path(path).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


@dataclass
class Snapshot:
    path: Path
    seconds: float
    size_bytes: int


def take_snapshot(
    db_path: PathLike,
    folder: PathLike,
    keep: int,
    taken_at: Optional[datetime] = None,
) -> Snapshot:
    """Copies the database `db_path` to a new snapshot in `folder`, then
    deletes the oldest snapshots beyond `keep`.

    A snapshot taken in the same second as the newest replaces it: it is a
    copy of the same database, at least as recent.

    Raises:
        FileNotFoundError: `db_path` doesn't exist.
        sqlite3.Error, OSError: the copy failed; no snapshot is left.
    """
    db_path = Path(db_path).resolve()
    if not db_path.is_file():
        raise FileNotFoundError(f"No database at {db_path}")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    _remove_temporary_files(folder)

    started = time.monotonic()
    name = snapshot_name(taken_at or datetime.now(timezone.utc))
    target = folder / name
    temporary = folder / f".{name}.tmp"
    try:
        source = sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)
        try:
            copy = sqlite3.connect(temporary)
            try:
                # a single step reads one state of the database (pages=-1); a
                # copy in several steps would start over at each write
                source.backup(copy, pages=-1)
                # the copy of a WAL database is in WAL mode: switch it to the
                # rollback journal, so that it needs no -wal or -shm file
                copy.execute("PRAGMA journal_mode=DELETE").fetchall()
            finally:
                copy.close()
        finally:
            source.close()
        _fsync(temporary)
        os.replace(temporary, target)
    except BaseException:
        _remove_temporary_files(folder)
        raise
    _fsync(folder)
    _prune(folder, keep)
    return Snapshot(path=target, seconds=time.monotonic() - started, size_bytes=target.stat().st_size)


def _remove_temporary_files(folder: Path) -> None:
    """Removes the temporary files of snapshots that didn't finish."""
    for path in folder.glob(f"{_TEMPORARY_PREFIX}*.sqlite.tmp*"):
        try:
            path.unlink()
        except OSError:
            pass


def _prune(folder: Path, keep: int) -> None:
    for path in list_snapshots(folder)[:-keep]:
        try:
            path.unlink()
        except OSError as error:
            logger.warning(f"Could not delete the old snapshot {path}: {error}")


def _fsync(path: Path) -> None:
    """Flushes a file, or a folder's entries, to disk (best-effort for folders,
    which some file systems can't open)."""
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        if path.is_dir():
            return
        raise
    try:
        os.fsync(descriptor)
    except OSError:
        if not path.is_dir():
            raise
    finally:
        os.close(descriptor)


def _format_size(size_bytes: int) -> str:
    size = float(size_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size_bytes} B"  # pragma: no cover


class DatabaseSnapshots:
    """Takes the snapshots of a runner's database: every `interval_minutes`
    in a worker thread (`start_if_due`, called from the runner's main loop),
    and once when the runner stops (`take_final`). Never two at once.

    A failed snapshot is logged, and never stops the run.
    """

    def __init__(
        self,
        db_path: PathLike,
        folder: PathLike,
        interval_minutes: Optional[float],
        keep: int = 3,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.db_path = Path(db_path)
        self.folder = Path(folder)
        self.interval_minutes = interval_minutes
        self.keep = keep
        self._clock = clock
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._next_due = clock() + self.interval_seconds if self.enabled else float("inf")
        self.last: Optional[Snapshot] = None

    @classmethod
    def from_config(cls, db_config: Any, results_dir: PathLike) -> "DatabaseSnapshots":
        """The snapshots of a runner with `db_config`, once its `db_path` is
        the path of the database (the runner sets it under `results_dir`)."""
        snapshots = cls(
            db_path=db_config.db_path,
            folder=snapshot_folder(results_dir, getattr(db_config, "snapshot_dir", None)),
            interval_minutes=getattr(db_config, "snapshot_interval_minutes", None),
            keep=getattr(db_config, "snapshot_keep", 3),
        )
        if snapshots.enabled:
            logger.info(
                f"Database snapshots every {snapshots.interval_minutes:g} min in "
                f"{snapshots.folder} (the newest {snapshots.keep} are kept)"
            )
        return snapshots

    @property
    def enabled(self) -> bool:
        return self.interval_minutes is not None

    @property
    def interval_seconds(self) -> float:
        return float(self.interval_minutes) * 60 if self.enabled else float("inf")

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start_if_due(self) -> bool:
        """Starts a snapshot in a worker thread if one is due and none is
        being taken. Returns whether one was started."""
        if not self.enabled or self.running or self._clock() < self._next_due:
            return False
        self._next_due = self._clock() + self.interval_seconds
        # a daemon thread: a crash of the run is never held up by a snapshot,
        # whose temporary file the next one removes
        self._thread = threading.Thread(target=self._take, name="database-snapshot", daemon=True)
        self._thread.start()
        return True

    def wait(self, timeout: Optional[float] = None) -> None:
        """Waits for the snapshot being taken, if any."""
        if self._thread is not None:
            self._thread.join(timeout)

    def take_final(self) -> Optional[Snapshot]:
        """Takes a snapshot now, after the one being taken, if any: the last
        one of a run, or of an evolution period. `None` if snapshots are off
        or it failed."""
        if not self.enabled:
            return None
        self.wait()
        snapshot = self._take()
        self._next_due = self._clock() + self.interval_seconds
        return snapshot

    def _take(self) -> Optional[Snapshot]:
        with self._lock:
            try:
                snapshot = take_snapshot(self.db_path, self.folder, self.keep)
            except Exception as error:
                logger.warning(f"Could not take a snapshot of the database {self.db_path}: {error}")
                return None
        logger.info(
            f"Database snapshot {snapshot.path.name}: {_format_size(snapshot.size_bytes)} "
            f"in {snapshot.seconds:.1f} s"
        )
        self.last = snapshot
        return snapshot
