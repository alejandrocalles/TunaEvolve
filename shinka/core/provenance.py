"""What a run records so that each of its programs can be traced, afterwards,
to the code, configuration and model that produced it.

Each launch of a run, first or resumed, appends one line to
`<results_dir>/run_launches.jsonl` and writes `<results_dir>/launches/<NNN>/`,
where `NNN` is the index of the launch. Nothing is ever rewritten:

- `config.yaml`: the resolved configuration (Hydra entry points only).
- `code.patch`: the uncommitted changes to the tracked files, if any.
- `untracked/`: the untracked files that git doesn't ignore, if any.
- `task/`: the task's files outside the repository, if any, under their
  absolute path.
- `code/`: a copy of the code, with `evo_config.copy_source_code`, or always
  when the code isn't in a git repository.

The programs of a launch are those from its `first_generation` on, up to the
`first_generation` of the next launch.

The configuration is saved as it is: secrets belong in the environment (e.g.
`.env`), never in a configuration file.

The folders of other runs (those with a `.hydra` folder, which Hydra creates
in each output folder) are never taken for code, even inside the repository or
a task's folder: they are skipped, with a warning.

The record is best-effort: `record_launch` logs a failure and never raises.
A launch it fails to record still gets its line, with its `first_generation`,
a `code_version` of `null` and the `error`, so that its programs are never
attributed to the launch before it.
"""

import hashlib
import importlib.metadata
import importlib.util
import json
import logging
import os
import platform
import shutil
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Tuple

import yaml

logger = logging.getLogger(__name__)

LAUNCHES_FILE = "run_launches.jsonl"
LAUNCHES_DIR = "launches"
CONFIG_FILE = "config.yaml"
PATCH_FILE = "code.patch"
UNTRACKED_DIR = "untracked"
TASK_DIR = "task"
CODE_DIR = "code"

# The metadata key of the checkpoint that served a program of the local model
MODEL_CHECKPOINT_METADATA_KEY = "model_checkpoint"

# The task hooks and the evaluator, whose modules are task files
TASK_TARGET_KEYS = ("evaluate_function", "launch_validation_hook", "task_msg_builder", "post_evaluation_hook")

# The code copied by `evo_config.copy_source_code`, relative to the repository,
# besides the task's folders
SOURCE_PATHS = ("shinka", "configs", "main.py", "pyproject.toml", "uv.lock", ".python-version")
SKIPPED_DIR_NAMES = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", ".git"}
SKIPPED_SUFFIXES = (".pyc", ".pyo")

# Files larger than this aren't code (videos, datasets...): they are neither
# copied nor hashed, only listed with their size, which the code version covers
LARGE_FILE_BYTES = 5 * 1024 * 1024

PACKAGES = (
    "shinka", "torch", "vllm", "transformers", "trl", "peft",
    "openai", "anthropic", "google-genai", "numpy", "galois",
)

# The folder Hydra creates in the output folder of each run: a folder that has
# one holds the outputs of a run, not code
HYDRA_DIR = ".hydra"

GIT_TIMEOUT_SECONDS = 60


def repository_root() -> Path:
    """The folder that holds the `shinka` package: the repository, for a
    checkout of this project."""
    return Path(__file__).resolve().parents[2]


def record_launch(
    results_dir: str | Path,
    *,
    resumed: bool,
    first_generation: int,
    run_config: Optional[Mapping[str, Any]] = None,
    run_fingerprint: Optional[Dict[str, Any]] = None,
    init_program_path: Optional[str] = None,
    eval_program_path: Optional[str] = None,
    copy_source_code: bool = False,
    root: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    """Records a launch of the run in `results_dir` (see the module docstring).

    Args:
        results_dir: the output folder of the run.
        resumed: whether the launch resumes the run.
        first_generation: the first generation the launch runs.
        run_config: the resolved configuration as plain data, or `None` for a
            runner built without Hydra.
        run_fingerprint: the run fingerprint of the configuration.
        init_program_path, eval_program_path: the task's initial and
            evaluation programs.
        copy_source_code: whether to copy the code into the launch's folder.
        root: the repository (by default, `repository_root()`).

    Returns:
        The line appended to `run_launches.jsonl` (with a `code_version` of
        `None` and the `error` if the launch couldn't be recorded), or `None`
        if no line could be written.
    """
    results_dir = Path(results_dir).resolve()
    index = None
    try:
        results_dir.mkdir(parents=True, exist_ok=True)
        index = next_launch_index(results_dir)
        return _record_launch(
            results_dir,
            index=index,
            resumed=resumed,
            first_generation=first_generation,
            run_config=run_config,
            run_fingerprint=run_fingerprint,
            init_program_path=init_program_path,
            eval_program_path=eval_program_path,
            copy_source_code=copy_source_code,
            root=(root or repository_root()).resolve(),
        )
    except Exception as error:
        logger.warning(f"Could not record the launch of the run in {results_dir}", exc_info=True)
        return _record_failed_launch(results_dir, index, resumed, first_generation, error)


def _record_failed_launch(
    results_dir: Path, index: Optional[int], resumed: bool, first_generation: int, error: Exception
) -> Optional[Dict[str, Any]]:
    """Appends the line of a launch that couldn't be recorded: what tells which
    programs are its own, without its code version."""
    try:
        record = {
            "launch": next_launch_index(results_dir) if index is None else index,
            **_launch_basics(resumed, first_generation),
            "code_version": None,
            "error": f"{type(error).__name__}: {error}",
        }
        _append_line(results_dir, record)
    except Exception:
        logger.warning(f"Could not write the line of the launch in {results_dir / LAUNCHES_FILE} either", exc_info=True)
        return None
    logger.warning(f"Launch {record['launch']} recorded in {results_dir / LAUNCHES_FILE} without its code version")
    return record


def _launch_basics(resumed: bool, first_generation: int) -> Dict[str, Any]:
    return {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "entry_point": Path(sys.argv[0]).name if sys.argv and sys.argv[0] else None,
        "argv": list(sys.argv),
        "resumed": bool(resumed),
        "first_generation": int(first_generation),
    }


def _append_line(results_dir: Path, record: Dict[str, Any]) -> None:
    with open(results_dir / LAUNCHES_FILE, "a", encoding="utf-8") as file:
        file.write(json.dumps(record, sort_keys=False) + "\n")
        file.flush()
        os.fsync(file.fileno())


def _record_launch(
    results_dir: Path,
    *,
    index: int,
    resumed: bool,
    first_generation: int,
    run_config: Optional[Mapping[str, Any]],
    run_fingerprint: Optional[Dict[str, Any]],
    init_program_path: Optional[str],
    eval_program_path: Optional[str],
    copy_source_code: bool,
    root: Path,
) -> Dict[str, Any]:
    run_config = _to_plain(run_config)
    launch_dir = results_dir / LAUNCHES_DIR / f"{index:03d}"
    launch_dir.mkdir(parents=True, exist_ok=False)
    # the run's own outputs are never code, even inside the repository
    excluded = [results_dir]
    large_files: List[Dict[str, Any]] = []

    config_path = None
    if run_config is not None:
        config_path = launch_dir / CONFIG_FILE
        config_path.write_text(yaml.safe_dump(run_config, sort_keys=False), encoding="utf-8")

    task_paths = find_task_paths(init_program_path, eval_program_path, run_config)
    external = [(path, recursive) for path, recursive in task_paths if not _is_within(path, root)]
    task_hash = None
    if external:
        manifest = _copy_files(_external_task_files(external, excluded), launch_dir / TASK_DIR, large_files)
        task_hash = manifest_hash(manifest)

    git = git_state(root, excluded)
    copied_code = copy_source_code or git is None
    code_hash = None
    if copied_code:
        files = source_files(root, task_paths, excluded)
        code_hash = manifest_hash(_copy_files(files, launch_dir / CODE_DIR, large_files))

    if git is not None:
        commit, patch, untracked = git
        version = f"git:{commit}"
        dirty = hashlib.sha256(patch)
        if patch:
            (launch_dir / PATCH_FILE).write_bytes(patch)
        if untracked:
            files = [(root / relative, Path(relative)) for relative in untracked]
            dirty.update(manifest_hash(_copy_files(files, launch_dir / UNTRACKED_DIR, large_files)).encode())
        if patch or untracked:
            version += f"+dirty:{dirty.hexdigest()[:12]}"
    else:
        version = f"source:{code_hash[:12]}"
    if task_hash is not None:
        version += f"+task:{task_hash[:12]}"

    record = {
        "launch": index,
        **_launch_basics(resumed, first_generation),
        "code_version": version,
        "code_copied": copied_code,
        "task_files_outside_repository": [str(path) for path, _ in external],
        "large_files_skipped": large_files,
        "packages": package_versions(),
        "environment_sha256": environment_hash(),
        "uv_lock_sha256": file_hash(root / "uv.lock") if (root / "uv.lock").is_file() else None,
        "run_fingerprint": run_fingerprint,
        "config": str(config_path.relative_to(results_dir)) if config_path else None,
    }
    # the line comes last: it says the launch's folder is complete
    _append_line(results_dir, record)
    logger.info(f"Launch {index} recorded in {results_dir / LAUNCHES_FILE}: code version {version}")
    return record


def next_launch_index(results_dir: Path) -> int:
    """The index of the next launch: the number of launches already recorded,
    or past the last launch folder if a launch couldn't write its line."""
    count = 0
    launches_file = results_dir / LAUNCHES_FILE
    if launches_file.is_file():
        count = sum(1 for line in launches_file.read_text(encoding="utf-8").splitlines() if line.strip())
    launches_dir = results_dir / LAUNCHES_DIR
    if launches_dir.is_dir():
        indices = [int(path.name) for path in launches_dir.iterdir() if path.name.isdigit()]
        count = max([count, *(index + 1 for index in indices)])
    return count


# ==============================================================================
#       Code version
# ==============================================================================

def _git(root: Path, *args: str) -> Optional[bytes]:
    """The output of a git command in `root`, or `None` if it fails."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def git_state(root: Path, excluded: Iterable[Path] = ()) -> Optional[Tuple[str, bytes, List[str]]]:
    """The commit of the repository `root`, the patch of its uncommitted
    changes to tracked files, and its untracked files that git doesn't ignore
    (relative paths, without those in `excluded`), or `None` if `root` isn't
    the top of a git repository with a commit."""
    top = _git(root, "rev-parse", "--show-toplevel")
    # `root` in a larger repository is not a checkout of this project (e.g. the
    # package installed in a virtual environment inside another repository)
    if top is None or Path(os.fsdecode(top.strip())).resolve() != root:
        return None
    commit = _git(root, "rev-parse", "--verify", "HEAD")
    patch = _git(root, "diff", "HEAD", "--binary", "--no-ext-diff", "--no-color", "--no-textconv")
    untracked = _git(root, "ls-files", "--others", "--exclude-standard", "-z")
    if commit is None or patch is None or untracked is None:
        return None
    excluded = [Path(path).resolve() for path in excluded]
    is_run_folder: Dict[Path, bool] = {}
    run_folders = set()
    untracked_files = []
    for name in (os.fsdecode(entry) for entry in untracked.split(b"\0") if entry):
        path = root / name
        if not path.is_file() or any(_is_within(path.resolve(), folder) for folder in excluded):
            continue
        run_folder = _run_folder_of(path, root, is_run_folder)
        if run_folder is not None:
            run_folders.add(run_folder)
            continue
        untracked_files.append(name)
    for folder in sorted(run_folders):
        _warn_run_folder(folder)
    return commit.decode().strip(), patch, sorted(untracked_files)


def _run_folder_of(path: Path, top: Path, is_run_folder: Dict[Path, bool]) -> Optional[Path]:
    """The folder below `top` that holds `path` and the outputs of a run (it
    has a `.hydra` folder), if any. `is_run_folder` caches the folders seen."""
    for folder in path.parents:
        if not _is_within(folder, top) or folder == top:
            return None
        if folder not in is_run_folder:
            is_run_folder[folder] = (folder / HYDRA_DIR).is_dir()
        if is_run_folder[folder]:
            return folder
    return None


def _warn_run_folder(folder: Path) -> None:
    logger.warning(
        f"Skipping {folder} in the launch record: it holds the outputs of a run (it has a {HYDRA_DIR} "
        "folder), not code. Keep the outputs of runs out of the repository and of the tasks' folders, "
        "or add them to .gitignore"
    )


def find_task_paths(
    init_program_path: Optional[str],
    eval_program_path: Optional[str],
    run_config: Optional[Mapping[str, Any]],
) -> List[Tuple[Path, bool]]:
    """The task's files, as `(path, recursive)`: the initial and evaluation
    programs, the module of each task hook and the folder of the evaluator's
    module (`recursive`). Those that don't exist are left out."""
    paths: List[Tuple[Path, bool]] = []
    for program in (init_program_path, eval_program_path):
        if program and Path(program).is_file():
            paths.append((Path(program).resolve(), False))
    for key in TASK_TARGET_KEYS:
        section = (run_config or {}).get(key)
        target = section.get("_target_") if isinstance(section, Mapping) else None
        if not target:
            continue
        module_file = _module_file(target)
        if module_file is None:
            logger.warning(f"Could not find the module of `{key}._target_` ({target}): it isn't recorded")
        elif key == "evaluate_function":
            paths.append((module_file.parent, True))
        else:
            paths.append((module_file, False))
    # without duplicates, in order
    return list(dict.fromkeys(paths))


def _module_file(target: str) -> Optional[Path]:
    """The file of the module of `target`, a dotted path to a function or
    class (the longest prefix that is a module)."""
    parts = target.split(".")
    for end in range(len(parts) - 1, 0, -1):
        try:
            spec = importlib.util.find_spec(".".join(parts[:end]))
        except (ImportError, ValueError, AttributeError):
            continue
        if spec is not None and spec.origin and os.path.isfile(spec.origin):
            return Path(spec.origin).resolve()
    return None


def _external_task_files(paths: Iterable[Tuple[Path, bool]], excluded: List[Path]) -> List[Tuple[Path, Path]]:
    """The task files outside the repository, with their path under `task/`:
    their absolute path without its anchor."""
    files = []
    for path, recursive in paths:
        for file in (_walk(path, excluded) if recursive else [path]):
            files.append((file, Path(*file.parts[1:])))
    return files


def source_files(root: Path, task_paths: Iterable[Tuple[Path, bool]], excluded: List[Path]) -> List[Tuple[Path, Path]]:
    """The files copied by `copy_source_code`, with their path relative to
    `root`: `SOURCE_PATHS`, and the folder of each task file in `root` (only
    the file itself if its folder is `root`, e.g. `initial.py` at the top)."""
    files: Dict[Path, Path] = {}
    for relative in SOURCE_PATHS:
        path = root / relative
        for file in (_walk(path, excluded) if path.is_dir() else [path] if path.is_file() else []):
            files[file] = file.relative_to(root)
    for path, recursive in task_paths:
        if not _is_within(path, root):
            continue
        folder = path if recursive else path.parent
        for file in (_walk(folder, excluded) if folder != root else [path] if path.is_file() else []):
            files[file] = file.relative_to(root)
    return sorted(files.items(), key=lambda item: item[1])


def _walk(folder: Path, excluded: List[Path]) -> Iterator[Path]:
    """The files in `folder` and its subfolders, without caches, compiled
    files, anything in `excluded` and the folders of runs (see `HYDRA_DIR`)."""
    for current, dirs, names in os.walk(folder):
        current_path = Path(current)
        kept = []
        for name in sorted(dirs):
            path = current_path / name
            if name in SKIPPED_DIR_NAMES or any(_is_within(path.resolve(), other) for other in excluded):
                continue
            if (path / HYDRA_DIR).is_dir():
                _warn_run_folder(path)
                continue
            kept.append(name)
        dirs[:] = kept
        for name in sorted(names):
            path = current_path / name
            if name.endswith(SKIPPED_SUFFIXES) or not path.is_file():
                continue
            # not resolved: a symbolic link keeps its path in the folder
            yield path


def _copy_files(
    files: Iterable[Tuple[Path, Path]], destination: Path, large_files: List[Dict[str, Any]]
) -> Dict[str, str]:
    """Copies each `(source, relative path)` under `destination`, except the
    large files, which are appended to `large_files`. Returns the manifest of
    the files: their relative path and SHA-256, or size for a large file."""
    manifest: Dict[str, str] = {}
    for source, relative in files:
        key = relative.as_posix()
        size = source.stat().st_size
        if size > LARGE_FILE_BYTES:
            manifest[key] = f"size:{size}"
            large_files.append({"path": str(source), "bytes": size})
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        manifest[key] = file_hash(target)
    return manifest


def manifest_hash(manifest: Mapping[str, str]) -> str:
    """A hash of a manifest of files: equal for two sets of files only if they
    have the same paths and contents."""
    digest = hashlib.sha256()
    for path in sorted(manifest):
        digest.update(f"{path}\0{manifest[path]}\n".encode())
    return digest.hexdigest()


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_within(path: Path, folder: Path) -> bool:
    return path == folder or folder in path.parents


# ==============================================================================
#       Environment and configuration
# ==============================================================================

def package_versions() -> Dict[str, Optional[str]]:
    """The versions of Python and of the packages of `PACKAGES` that are installed."""
    versions: Dict[str, Optional[str]] = {"python": platform.python_version()}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def environment_hash() -> str:
    """A hash of the `name==version` of every installed distribution."""
    installed = sorted({
        f"{(dist.metadata['Name'] or '').lower()}=={dist.version}"
        for dist in importlib.metadata.distributions()
    })
    return hashlib.sha256("\n".join(installed).encode()).hexdigest()


def _to_plain(value: Any) -> Any:
    """`value` with any OmegaConf container turned into plain data."""
    try:
        from omegaconf import OmegaConf
    except ImportError:  # pragma: no cover - Hydra always brings OmegaConf
        return value
    if OmegaConf.is_config(value):
        return OmegaConf.to_container(value, resolve=True)
    return value
