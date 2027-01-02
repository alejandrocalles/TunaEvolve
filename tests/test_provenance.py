"""Tests of the launch records of a run (`shinka.core.provenance`), of the
checkpoint stamped on the programs of the local model, and of their wiring in
the runners."""
import json
import logging
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from omegaconf import OmegaConf

import shinka.core.provenance as provenance
import shinka.database.dbase as dbase
from shinka.core.provenance import (
    CODE_DIR,
    LAUNCHES_DIR,
    LAUNCHES_FILE,
    MODEL_CHECKPOINT_METADATA_KEY,
    PATCH_FILE,
    TASK_DIR,
    UNTRACKED_DIR,
    record_launch,
)
from shinka.core.runner import EvolutionConfig, EvolutionRunner, PatchJob, TunaEvolutionRunner
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.launch import LocalJobConfig
from shinka.llm import AsyncClientConfig
from shinka.utils import load_df


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch):
    """Git commands that don't read the user's configuration."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def git(root, *args):
    return subprocess.run(
        ["git", "-C", str(root), "-c", "user.name=test", "-c", "user.email=test@example.com", *args],
        check=True, capture_output=True, text=True,
    ).stdout.strip()


def make_code(root: Path) -> Path:
    """A small copy of the project's layout in `root`."""
    (root / "shinka").mkdir(parents=True)
    (root / "shinka" / "__init__.py").write_text("VERSION = 1\n")
    (root / "configs").mkdir()
    (root / "configs" / "config.yaml").write_text("a: 1\n")
    (root / "main.py").write_text("print('main')\n")
    (root / "uv.lock").write_text("lock\n")
    (root / "docs").mkdir()
    (root / "docs" / "notes.md").write_text("not copied\n")
    return root


@pytest.fixture
def repo(tmp_path):
    root = make_code(tmp_path / "repo")
    (root / ".gitignore").write_text("ignored.txt\n")
    git(root, "init", "-q")
    git(root, "add", ".")
    git(root, "commit", "-q", "-m", "initial")
    return root


def launch(results_dir, root, **kwargs):
    kwargs.setdefault("resumed", False)
    kwargs.setdefault("first_generation", 0)
    return record_launch(results_dir, root=root, **kwargs)


def lines(results_dir):
    return [json.loads(line) for line in (results_dir / LAUNCHES_FILE).read_text().splitlines()]


# ==============================================================================
#       Code version
# ==============================================================================

def test_clean_repository_records_its_commit(repo, tmp_path):
    record = launch(tmp_path / "out", repo)
    commit = git(repo, "rev-parse", "HEAD")
    assert record["code_version"] == f"git:{commit}"
    assert record["code_copied"] is False
    launch_dir = tmp_path / "out" / LAUNCHES_DIR / "000"
    assert not (launch_dir / PATCH_FILE).exists() and not (launch_dir / CODE_DIR).exists()
    assert lines(tmp_path / "out") == [record]


def test_changed_tracked_file_makes_the_version_dirty_and_saves_the_patch(repo, tmp_path):
    (repo / "main.py").write_text("print('changed')\n")
    record = launch(tmp_path / "out", repo)
    commit = git(repo, "rev-parse", "HEAD")
    assert record["code_version"].startswith(f"git:{commit}+dirty:")
    patch = (tmp_path / "out" / LAUNCHES_DIR / "000" / PATCH_FILE).read_text()
    assert "+print('changed')" in patch
    # the patch rebuilds the code from the commit
    git(repo, "checkout", "-q", "--", "main.py")
    git(repo, "apply", str(tmp_path / "out" / LAUNCHES_DIR / "000" / PATCH_FILE))
    assert (repo / "main.py").read_text() == "print('changed')\n"


def test_untracked_files_change_the_version_and_ignored_ones_do_not(repo, tmp_path):
    clean = launch(tmp_path / "clean", repo)["code_version"]
    (repo / "ignored.txt").write_text("ignored\n")
    assert launch(tmp_path / "ignored", repo)["code_version"] == clean

    (repo / "shinka" / "new_module.py").write_text("NEW = 1\n")
    record = launch(tmp_path / "untracked", repo)
    assert record["code_version"].startswith(clean + "+dirty:")
    copied = tmp_path / "untracked" / LAUNCHES_DIR / "000" / UNTRACKED_DIR / "shinka" / "new_module.py"
    assert copied.read_text() == "NEW = 1\n"

    (repo / "shinka" / "new_module.py").write_text("NEW = 2\n")
    assert launch(tmp_path / "changed", repo)["code_version"] != record["code_version"]


def test_the_output_folder_of_the_run_is_not_code(repo):
    """A run launched from the repository writes its output folder in it,
    which git may not ignore."""
    clean = launch(repo / "results" / "run", repo)["code_version"]
    # the run writes to its folder, then resumes
    (repo / "results" / "run" / "evolution_db.sqlite").write_bytes(b"data")
    record = launch(repo / "results" / "run", repo, resumed=True)
    assert record["code_version"] == clean
    assert not (repo / "results" / "run" / LAUNCHES_DIR / "001" / UNTRACKED_DIR).exists()


def make_run_folder(folder: Path) -> None:
    """The output folder of a run, as Hydra and the runner leave it."""
    (folder / ".hydra").mkdir(parents=True)
    (folder / ".hydra" / "config.yaml").write_text("a: 1\n")
    (folder / "gen_1_branch_0").mkdir()
    (folder / "gen_1_branch_0" / "main.py").write_text("x = 1\n")


def test_the_output_folders_of_other_runs_are_not_code(repo, tmp_path, caplog):
    """With a `results_dir` that git doesn't ignore, the folders of earlier
    runs are untracked: they would change the code version at each launch."""
    clean = launch(tmp_path / "clean", repo)["code_version"]
    make_run_folder(repo / "runs" / "earlier")
    (repo / "shinka" / "new_module.py").write_text("NEW = 1\n")
    with caplog.at_level(logging.WARNING):
        record = launch(tmp_path / "out", repo)
    untracked = tmp_path / "out" / LAUNCHES_DIR / "000" / UNTRACKED_DIR
    assert sorted(path.relative_to(untracked).as_posix() for path in untracked.rglob("*") if path.is_file()) == [
        "shinka/new_module.py"
    ]
    assert f"Skipping {repo / 'runs' / 'earlier'}" in caplog.text

    # another run doesn't change the version
    make_run_folder(repo / "runs" / "later")
    assert launch(tmp_path / "again", repo)["code_version"] == record["code_version"] != clean


def test_the_output_folders_of_runs_in_a_task_folder_are_not_code(repo, tmp_path, monkeypatch, caplog):
    package = tmp_path / "tasks" / "task_with_runs"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "evaluate.py").write_text("def main(program_path, results_dir): pass\n")
    make_run_folder(package / "results" / "earlier")
    monkeypatch.syspath_prepend(str(tmp_path / "tasks"))

    run_config = {"evaluate_function": {"_target_": "task_with_runs.evaluate.main", "program_path": "???"}}
    with caplog.at_level(logging.WARNING):
        record = launch(tmp_path / "out", repo, run_config=run_config)
    copied = tmp_path / "out" / LAUNCHES_DIR / "000" / TASK_DIR / Path(*package.parts[1:])
    assert sorted(path.name for path in copied.rglob("*") if path.is_file()) == ["__init__.py", "evaluate.py"]
    assert f"Skipping {package / 'results' / 'earlier'}" in caplog.text

    make_run_folder(package / "results" / "later")
    assert launch(tmp_path / "again", repo, run_config=run_config)["code_version"] == record["code_version"]


@pytest.mark.parametrize("command", [["main.py"], ["-m", "shinka.launch_hydra"]])
def test_hydra_creates_the_hydra_folder_in_the_output_folder(command, tmp_path):
    """The run folders are recognized by their `.hydra` folder: check that
    both entry points still get one from Hydra. They are run as commands,
    since Hydra finds the configurations of a script only when it is run, and
    stop at their first step (the task's launch validation), once Hydra has
    set up the output folder."""
    root = Path(__file__).resolve().parents[1]
    output_dir = tmp_path / "out"
    completed = subprocess.run(
        [sys.executable, *command, f"output_dir={output_dir}", "++launch_validation_hook={_target_:sys.exit}"],
        cwd=root, capture_output=True, text=True, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr[-2000:]
    assert (output_dir / ".hydra" / "config.yaml").is_file()


def test_large_untracked_files_are_listed_not_copied(repo, tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "LARGE_FILE_BYTES", 10)
    (repo / "data.bin").write_bytes(b"x" * 100)
    record = launch(tmp_path / "out", repo)
    assert "+dirty:" in record["code_version"]
    assert record["large_files_skipped"] == [{"path": str(repo / "data.bin"), "bytes": 100}]
    assert not (tmp_path / "out" / LAUNCHES_DIR / "000" / UNTRACKED_DIR / "data.bin").exists()


def test_copy_of_the_code_on_request(repo, tmp_path):
    record = launch(tmp_path / "out", repo, copy_source_code=True)
    assert record["code_version"].startswith("git:") and record["code_copied"] is True
    code = tmp_path / "out" / LAUNCHES_DIR / "000" / CODE_DIR
    assert (code / "shinka" / "__init__.py").is_file() and (code / "uv.lock").is_file()
    assert not (code / "docs").exists()


def test_without_git_the_code_is_copied_and_hashed(tmp_path):
    root = make_code(tmp_path / "code")
    (root / "shinka" / "__pycache__").mkdir()
    (root / "shinka" / "__pycache__" / "x.pyc").write_bytes(b"compiled")
    first = launch(tmp_path / "out", root)
    assert first["code_version"].startswith("source:") and first["code_copied"] is True
    code = tmp_path / "out" / LAUNCHES_DIR / "000" / CODE_DIR
    assert (code / "main.py").read_text() == "print('main')\n"
    assert not (code / "shinka" / "__pycache__").exists()

    # stable for the same code, but not for another
    assert launch(tmp_path / "again", root)["code_version"] == first["code_version"]
    (root / "shinka" / "__init__.py").write_text("VERSION = 2\n")
    assert launch(tmp_path / "changed", root)["code_version"] != first["code_version"]


def test_a_folder_inside_another_repository_is_not_a_checkout(repo, tmp_path):
    """E.g. the package installed in a virtual environment of another repository."""
    installed = make_code(repo / "venv" / "site-packages")
    assert launch(tmp_path / "out", installed)["code_version"].startswith("source:")


# ==============================================================================
#       Task files
# ==============================================================================

def test_task_files_outside_the_repository_are_copied_and_versioned(repo, tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    (task / "initial.py").write_text("x = 1\n")
    clean = launch(tmp_path / "clean", repo)["code_version"]

    record = launch(tmp_path / "out", repo, init_program_path=str(task / "initial.py"))
    assert record["code_version"].startswith(clean + "+task:")
    assert record["task_files_outside_repository"] == [str(task / "initial.py")]
    copied = tmp_path / "out" / LAUNCHES_DIR / "000" / TASK_DIR / Path(*(task / "initial.py").parts[1:])
    assert copied.read_text() == "x = 1\n"

    (task / "initial.py").write_text("x = 2\n")
    assert launch(tmp_path / "changed", repo, init_program_path=str(task / "initial.py"))["code_version"] != record["code_version"]


def test_the_folder_of_the_evaluator_module_is_recorded(repo, tmp_path, monkeypatch):
    package = tmp_path / "tasks" / "my_task"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "evaluate.py").write_text("def main(program_path, results_dir): pass\n")
    (package / "helper.py").write_text("HELP = 1\n")
    monkeypatch.syspath_prepend(str(tmp_path / "tasks"))

    run_config = {"evaluate_function": {"_target_": "my_task.evaluate.main", "program_path": "???"}}
    record = launch(tmp_path / "out", repo, run_config=run_config)
    assert record["task_files_outside_repository"] == [str(package)]
    copied = tmp_path / "out" / LAUNCHES_DIR / "000" / TASK_DIR / Path(*package.parts[1:])
    assert (copied / "helper.py").read_text() == "HELP = 1\n"


def test_task_files_inside_the_repository_are_covered_by_git(repo, tmp_path):
    (repo / "examples").mkdir()
    (repo / "examples" / "initial.py").write_text("x = 1\n")
    git(repo, "add", ".")
    git(repo, "commit", "-q", "-m", "task")
    record = launch(tmp_path / "out", repo, init_program_path=str(repo / "examples" / "initial.py"))
    assert "+task:" not in record["code_version"] and record["task_files_outside_repository"] == []
    # and copied with the code
    record = launch(tmp_path / "copy", repo, init_program_path=str(repo / "examples" / "initial.py"), copy_source_code=True)
    assert (tmp_path / "copy" / LAUNCHES_DIR / "000" / CODE_DIR / "examples" / "initial.py").is_file()


# ==============================================================================
#       Launches and configuration
# ==============================================================================

def test_each_launch_appends_a_line_and_a_folder(repo, tmp_path):
    results_dir = tmp_path / "out"
    first = launch(results_dir, repo, run_config={"a": 1})
    first_config = (results_dir / LAUNCHES_DIR / "000" / "config.yaml").read_bytes()
    second = launch(results_dir, repo, resumed=True, first_generation=7, run_config={"a": 2})

    assert [line["launch"] for line in lines(results_dir)] == [0, 1]
    assert (first["resumed"], first["first_generation"]) == (False, 0)
    assert (second["resumed"], second["first_generation"]) == (True, 7)
    assert second["config"] == f"{LAUNCHES_DIR}/001/config.yaml"
    # the first launch's records are unchanged
    assert lines(results_dir)[0] == first
    assert (results_dir / LAUNCHES_DIR / "000" / "config.yaml").read_bytes() == first_config


def test_a_launch_that_could_not_write_its_line_keeps_its_folder(repo, tmp_path):
    results_dir = tmp_path / "out"
    (results_dir / LAUNCHES_DIR / "000").mkdir(parents=True)
    assert launch(results_dir, repo)["launch"] == 1


def test_the_resolved_configuration_is_saved_as_it_is(repo, tmp_path):
    config = OmegaConf.create({
        "output_dir": "${results_dir}/run",
        "results_dir": "results",
        "vllm_config": {"port": 8000, "env": {"SOME_SETTING": 1}},
        "evaluate_function": {"program_path": "???"},
    })
    record = launch(tmp_path / "out", repo, run_config=OmegaConf.to_container(config, resolve=True))
    saved = yaml.safe_load((tmp_path / "out" / record["config"]).read_text())
    assert saved == {**OmegaConf.to_container(config, resolve=True), "output_dir": "results/run"}


def test_without_a_configuration_none_is_saved(repo, tmp_path):
    record = launch(tmp_path / "out", repo)
    assert record["config"] is None
    assert not (tmp_path / "out" / LAUNCHES_DIR / "000" / "config.yaml").exists()


def test_the_launch_line_describes_the_environment(repo, tmp_path):
    record = launch(tmp_path / "out", repo, run_fingerprint={"n": 50})
    assert record["packages"]["python"] == ".".join(map(str, sys.version_info[:3]))
    assert "numpy" in record["packages"]
    assert len(record["environment_sha256"]) == 64
    assert record["uv_lock_sha256"] == provenance.file_hash(repo / "uv.lock")
    assert record["run_fingerprint"] == {"n": 50}
    assert record["argv"] == sys.argv and record["host"]


def test_a_failure_to_record_is_logged_and_the_run_goes_on(repo, tmp_path, caplog):
    not_a_folder = tmp_path / "file"
    not_a_folder.write_text("")
    with caplog.at_level(logging.WARNING):
        assert launch(not_a_folder, repo) is None
    assert "Could not record the launch" in caplog.text


def test_a_launch_that_could_not_be_recorded_still_gets_its_line(repo, tmp_path, monkeypatch, caplog):
    """Without its line, its programs would be attributed to the launch before it."""
    from shinka.cli.runs import Run

    results = tmp_path / "results"
    launch(results, repo)

    def broken_git_state(*args, **kwargs):
        raise RuntimeError("git broke")

    monkeypatch.setattr(provenance, "git_state", broken_git_state)
    with caplog.at_level(logging.WARNING):
        failed = launch(results, repo, resumed=True, first_generation=5)
    assert "without its code version" in caplog.text
    assert failed["launch"] == 1 and failed["first_generation"] == 5 and failed["resumed"]
    assert failed["code_version"] is None and failed["error"] == "RuntimeError: git broke"
    monkeypatch.undo()

    # the next launch comes after it, past the folder it left
    assert launch(results, repo, resumed=True, first_generation=9)["launch"] == 2
    assert [line["launch"] for line in lines(results)] == [0, 1, 2]
    run = Run.read(results)
    assert [run.launch_of(generation) for generation in (4, 5, 8, 9)] == [0, 1, 1, 2]


# ==============================================================================
#       Runners
# ==============================================================================

def make_real_runner(runner_class, tmp_path, run_config=None):
    init = tmp_path / "initial.py"
    init.write_text("x = 1\n")
    return runner_class(
        evo_config=EvolutionConfig(
            results_dir=str(tmp_path / "out"),
            llm_models=["local-test/model"],
            embedding_model=None,
            init_program_path=str(init),
            num_generations=5,
            async_llm_client_config=AsyncClientConfig(
                max_parallel_queries=[1], min_seconds_between_api_requests=[1]
            ),
        ),
        job_config=LocalJobConfig(eval_program_path=str(tmp_path / "evaluate.py")),
        db_config=DatabaseConfig(db_path="evolution_db.sqlite"),
        verbose=False,
        run_config=run_config,
    )


@pytest.mark.parametrize("runner_class", [TunaEvolutionRunner, EvolutionRunner])
def test_runners_record_each_launch(runner_class, tmp_path, monkeypatch):
    monkeypatch.setattr(dbase, "EmbeddingClient", lambda **kwargs: None)
    runner = make_real_runner(runner_class, tmp_path, run_config={"exp_name": "test"})
    for generation in range(3):
        runner.db.add(Program(id=f"p{generation}", code="x = 1\n", generation=generation, correct=True, combined_score=1.0))
        # the folders of the programs, where a resumed runner finds the best one
        for name in (f"gen_{generation}", f"gen_{generation}_branch_0"):
            (tmp_path / "out" / name).mkdir()
    runner.db.conn.close()

    make_real_runner(runner_class, tmp_path)
    first, second = lines(tmp_path / "out")
    assert (first["launch"], first["resumed"], first["first_generation"]) == (0, False, 0)
    assert (second["launch"], second["resumed"], second["first_generation"]) == (1, True, 3)
    assert first["config"] == f"{LAUNCHES_DIR}/000/config.yaml" and second["config"] is None
    assert str(tmp_path / "initial.py") in first["task_files_outside_repository"]


def patch_job(runner, model_name, parent_program=None):
    runner.llm = SimpleNamespace(get_kwargs=lambda: {"model_name": model_name})
    return PatchJob(
        runner=runner,
        current_gen=1,
        branch_id=0,
        parent_program=parent_program or SimpleNamespace(code="x = 1\n"),
        archive_programs=[],
        top_k_programs=[],
        system_msg="system",
        user_msg="user",
        patch_type="diff",
        meta_recommendations=(None, None, None),
    )


def test_programs_of_the_local_model_are_stamped_with_its_checkpoint(tmp_path):
    runner = TunaEvolutionRunner.__new__(TunaEvolutionRunner)
    runner.evo_config = EvolutionConfig(num_generations=5, num_branches_per_generation=2)
    runner.results_dir = str(tmp_path)
    runner.model_checkpoint = None
    # before the launcher sets a checkpoint, and for API models: no stamp
    assert MODEL_CHECKPOINT_METADATA_KEY not in patch_job(runner, "local-test/model").meta_patch_data

    runner.set_model_checkpoint(period=3, path="/checkpoints/period_3/latest")
    job = patch_job(runner, "local-test/model")
    assert job.meta_patch_data[MODEL_CHECKPOINT_METADATA_KEY] == {"period": 3, "path": "/checkpoints/period_3/latest"}
    assert MODEL_CHECKPOINT_METADATA_KEY not in patch_job(runner, "gemini-3-flash-preview").meta_patch_data

    # a job keeps the checkpoint it was created with
    runner.set_model_checkpoint(period=4, path="/checkpoints/period_4/latest")
    assert job.meta_patch_data[MODEL_CHECKPOINT_METADATA_KEY]["period"] == 3
    assert patch_job(runner, "local-test/model").meta_patch_data[MODEL_CHECKPOINT_METADATA_KEY]["period"] == 4


def test_the_checkpoint_stamp_reaches_the_stored_program(tmp_path, monkeypatch):
    """The stamp set when a patch job is created survives the job's run (which
    resets its metadata at each attempt), its submission and the storage of
    its program."""
    import asyncio
    from unittest.mock import MagicMock

    monkeypatch.setattr(dbase, "EmbeddingClient", lambda **kwargs: None)
    runner = make_real_runner(TunaEvolutionRunner, tmp_path)
    parent = Program(id="parent", code="x = 1\n", generation=0, correct=True, combined_score=1.0)
    runner.db.add(parent)
    runner.set_model_checkpoint(period=2, path="/checkpoints/period_2/latest")
    job = patch_job(runner, "local-test/model", parent_program=parent)

    async def failed_query(**kwargs):
        return None

    # every patch attempt fails, so the program is stored as a failed one,
    # which is stamped as well: the credit of a period needs its failures too
    runner.llm = SimpleNamespace(query=failed_query)
    runner.scheduler = MagicMock(time_limit_seconds=None, submit_async=MagicMock(return_value="job"),
                                 get_job_results=MagicMock(return_value=None))
    asyncio.run(job.run())
    [running_job] = runner.running_jobs
    runner._process_completed_job(running_job)

    # (the other programs are the parent and its copies on the other islands)
    [stored] = [program for program in runner.db.get_all_programs() if program.generation == 1]
    assert stored.metadata[MODEL_CHECKPOINT_METADATA_KEY] == {"period": 2, "path": "/checkpoints/period_2/latest"}
    runner.db.conn.close()


def test_the_period_is_a_column_of_the_programs(tmp_path, monkeypatch):
    monkeypatch.setattr(dbase, "EmbeddingClient", lambda **kwargs: None)
    assert load_df.MODEL_CHECKPOINT_METADATA_KEY == MODEL_CHECKPOINT_METADATA_KEY
    db = ProgramDatabase(DatabaseConfig(db_path=str(tmp_path / "db.sqlite")))
    db.add(Program(id="api", code="x = 1\n", generation=0, correct=True, combined_score=1.0))
    db.add(Program(
        id="local", code="x = 2\n", generation=1, correct=True, combined_score=2.0,
        metadata={MODEL_CHECKPOINT_METADATA_KEY: {"period": 2, "path": "/p"}},
    ))
    db.conn.close()
    frame = load_df.load_programs_to_df(str(tmp_path / "db.sqlite")).set_index("id")
    assert frame.loc["local", "period"] == 2
    assert pd.isna(frame.loc["api", "period"])


def test_a_launch_refused_by_main_leaves_no_launch_record(tmp_path, monkeypatch):
    """`main.py` checks the launch before it builds the runner, which would
    create the database and record the launch."""
    from hydra import compose, initialize_config_dir

    import main as main_module

    (tmp_path / "dpo_checkpoints" / "checkpoints_for_period_0").mkdir(parents=True)
    monkeypatch.setenv("TUNA_SKIP_CUDA_CHECK", "1")
    configs = Path(main_module.__file__).parent / "configs"
    with initialize_config_dir(config_dir=str(configs), version_base=None):
        cfg = compose(config_name="tuna_config", overrides=[f"output_dir={tmp_path}"])
    assert cfg.training_config.evotune.training_enabled
    with pytest.raises(SystemExit, match="existing checkpoint folder"):
        main_module.main.__wrapped__(cfg)
    assert sorted(path.name for path in tmp_path.iterdir()) == ["dpo_checkpoints"]
