"""Tests of the database snapshots (`shinka.database.snapshots`), their wiring
in the runners, and the commands that read them (`tuna_status`,
`tuna_export`)."""
import asyncio
import hashlib
import json
import logging
import os
import sqlite3
import subprocess
import sys
import threading
import time
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

import shinka.core.runner as runner_module
import shinka.database.dbase as dbase
import shinka.database.snapshots as snapshots
from shinka.cli import export, status
from shinka.cli.runs import Run
from shinka.core.provenance import LAUNCHES_FILE, MODEL_CHECKPOINT_METADATA_KEY
from shinka.core.run_safety import BUDGET_STOP_FILE, FINGERPRINT_METADATA_KEY, CostLedger
from shinka.core.runner import EvolutionConfig, EvolutionRunner, TunaEvolutionRunner
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.database.program_fields import prompt_sha256
from shinka.database.snapshots import (
    DatabaseSnapshots,
    list_snapshots,
    open_snapshot,
    snapshot_time,
    take_snapshot,
)
from shinka.launch import LocalJobConfig
from shinka.llm import AsyncClientConfig


@pytest.fixture(autouse=True)
def no_embeddings(monkeypatch):
    monkeypatch.setattr(dbase, "EmbeddingClient", lambda **kwargs: None)


def wal_database(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path, check_same_thread=False)
    connection.execute("PRAGMA journal_mode=WAL")
    connection.execute("CREATE TABLE items (id INTEGER PRIMARY KEY, batch INTEGER)")
    connection.execute("CREATE TABLE counter (total INTEGER)")
    connection.execute("INSERT INTO counter VALUES (0)")
    connection.commit()
    return connection


# ==============================================================================
#       Snapshots
# ==============================================================================

def test_a_snapshot_taken_during_writes_is_consistent_and_self_contained(tmp_path):
    """Each batch of rows and the counter are written in one transaction: a
    consistent copy always has as many rows as the counter says."""
    connection = wal_database(tmp_path / "evolution_db.sqlite")
    stop = threading.Event()

    def write():
        batch = 0
        while not stop.is_set():
            batch += 1
            connection.executemany("INSERT INTO items (batch) VALUES (?)", [(batch,)] * 50)
            connection.execute("UPDATE counter SET total = total + 50")
            connection.commit()

    writer = threading.Thread(target=write)
    writer.start()
    try:
        taken = []
        for second in range(5):
            time.sleep(0.02)
            moment = datetime(2026, 12, 31, 14, 0, second, tzinfo=timezone.utc)
            taken.append(take_snapshot(tmp_path / "evolution_db.sqlite", tmp_path / "snapshots", keep=10, taken_at=moment))
    finally:
        stop.set()
        writer.join()
        connection.close()

    assert sorted(os.listdir(tmp_path / "snapshots")) == [snapshot.path.name for snapshot in taken]
    totals = []
    for snapshot in taken:
        # the rollback journal, not WAL: readable alone (header bytes 18-19)
        assert snapshot.path.read_bytes()[18:20] == b"\x01\x01"
        copy = open_snapshot(snapshot.path)
        rows = copy.execute("SELECT count(*) FROM items").fetchone()[0]
        total = copy.execute("SELECT total FROM counter").fetchone()[0]
        assert copy.execute("PRAGMA journal_mode").fetchone()[0] == "delete"
        copy.close()
        assert rows == total
        totals.append(total)
    assert totals == sorted(totals) and totals[-1] > 0
    assert snapshot_time(taken[0].path) == datetime(2026, 12, 31, 14, 0, 0, tzinfo=timezone.utc)
    # reading them created no journal
    assert sorted(os.listdir(tmp_path / "snapshots")) == [snapshot.path.name for snapshot in taken]


def test_a_snapshot_is_never_visible_half_written(tmp_path, monkeypatch):
    wal_database(tmp_path / "evolution_db.sqlite").close()
    folder = tmp_path / "snapshots"
    seen = []
    flush = snapshots._fsync

    def checking_fsync(path):
        if path.name.endswith(".tmp"):
            # the copy is complete, not renamed yet: no reader can see it
            seen.append((path.exists(), list_snapshots(folder)))
        flush(path)

    monkeypatch.setattr(snapshots, "_fsync", checking_fsync)
    snapshot = take_snapshot(tmp_path / "evolution_db.sqlite", folder, keep=3)
    assert seen == [(True, [])]
    assert list_snapshots(folder) == [snapshot.path] and os.listdir(folder) == [snapshot.path.name]


def test_a_failed_snapshot_leaves_nothing(tmp_path):
    (tmp_path / "evolution_db.sqlite").write_bytes(b"not a database" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        take_snapshot(tmp_path / "evolution_db.sqlite", tmp_path / "snapshots", keep=3)
    assert os.listdir(tmp_path / "snapshots") == []
    with pytest.raises(FileNotFoundError):
        take_snapshot(tmp_path / "missing.sqlite", tmp_path / "snapshots", keep=3)


def test_the_newest_snapshots_are_kept(tmp_path):
    wal_database(tmp_path / "evolution_db.sqlite").close()
    folder = tmp_path / "snapshots"
    # left by a snapshot that didn't finish
    folder.mkdir()
    (folder / ".evolution_db.20261231T000000Z.sqlite.tmp").write_text("")
    start = datetime(2026, 12, 31, 14, 0, tzinfo=timezone.utc)
    for minute in range(5):
        take_snapshot(tmp_path / "evolution_db.sqlite", folder, keep=3, taken_at=start + timedelta(minutes=minute))
    assert [snapshot_time(path).minute for path in list_snapshots(folder)] == [2, 3, 4]
    assert len(os.listdir(folder)) == 3
    # a snapshot in the same second as the newest replaces it
    take_snapshot(tmp_path / "evolution_db.sqlite", folder, keep=3, taken_at=start + timedelta(minutes=4))
    assert [snapshot_time(path).minute for path in list_snapshots(folder)] == [2, 3, 4]


def test_without_the_setting_no_snapshot_is_taken(tmp_path):
    wal_database(tmp_path / "evolution_db.sqlite").close()
    taker = DatabaseSnapshots(tmp_path / "evolution_db.sqlite", tmp_path / "snapshots", interval_minutes=None)
    assert not taker.enabled
    assert not taker.start_if_due() and taker.take_final() is None
    assert not (tmp_path / "snapshots").exists()


def test_snapshots_are_taken_at_the_interval_and_never_two_at_once(tmp_path, monkeypatch):
    now = [0.0]
    release = threading.Event()
    calls = []

    def slow_snapshot(db_path, folder, keep):
        calls.append(threading.current_thread().name)
        release.wait(5)
        return snapshots.Snapshot(path=Path(folder) / "evolution_db.20261231T000000Z.sqlite", seconds=0.0, size_bytes=1)

    monkeypatch.setattr(snapshots, "take_snapshot", slow_snapshot)
    taker = DatabaseSnapshots(tmp_path / "db", tmp_path / "snapshots", interval_minutes=10, clock=lambda: now[0])
    assert not taker.start_if_due()  # not due before the interval
    now[0] = 600
    assert taker.start_if_due() and taker.running
    now[0] = 1300  # due again, but one is being taken
    assert not taker.start_if_due()
    release.set()
    taker.wait(5)
    assert calls == ["database-snapshot"]
    assert taker.start_if_due()  # the next one is due 10 min after the start of the last
    taker.wait(5)
    # the final one waits for the one being taken, then runs in the caller's thread
    assert taker.take_final() is not None and calls[-1] == threading.current_thread().name
    assert not taker.start_if_due()


def test_a_failed_snapshot_is_logged_and_the_run_goes_on(tmp_path, caplog):
    taker = DatabaseSnapshots(tmp_path / "missing.sqlite", tmp_path / "snapshots", interval_minutes=1)
    with caplog.at_level(logging.WARNING):
        assert taker.take_final() is None
    assert "Could not take a snapshot" in caplog.text


@pytest.mark.parametrize("settings", [
    {"snapshot_interval_minutes": 0}, {"snapshot_interval_minutes": -1},
    {"snapshot_keep": 0}, {"snapshot_keep": 1.5},
])
def test_invalid_snapshot_settings_are_refused(settings):
    with pytest.raises(ValueError, match="snapshot_"):
        DatabaseConfig(**settings)


def test_the_snapshot_folder_is_relative_to_the_results_folder(tmp_path):
    assert snapshots.snapshot_folder(tmp_path) == tmp_path / "snapshots"
    assert snapshots.snapshot_folder(tmp_path, "copies") == tmp_path / "copies"
    assert snapshots.snapshot_folder(tmp_path, "/scratch/copies") == Path("/scratch/copies")


# ==============================================================================
#       Runners
# ==============================================================================

def make_runner(runner_class, tmp_path):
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
        db_config=DatabaseConfig(db_path="evolution_db.sqlite", snapshot_interval_minutes=60),
        verbose=False,
    )


def test_the_tuna_runner_takes_a_last_snapshot_at_the_end_of_run(tmp_path):
    runner = make_runner(TunaEvolutionRunner, tmp_path)
    runner.db.add(Program(id="p0", code="x = 1\n", generation=0, correct=True, combined_score=1.0))
    assert runner.snapshots.enabled and runner.snapshots.folder == tmp_path / "out" / "snapshots"
    asyncio.run(runner.run(num_steps=0))
    [snapshot] = list_snapshots(tmp_path / "out" / "snapshots")
    copy = open_snapshot(snapshot)
    assert copy.execute("SELECT count(*) FROM programs WHERE id = 'p0'").fetchone()[0] == 1
    copy.close()
    runner.db.conn.close()


def test_the_tuna_runner_takes_a_last_snapshot_after_an_early_stop(tmp_path):
    runner = make_runner(TunaEvolutionRunner, tmp_path)
    runner.cost_ledger = CostLedger(max_cost=1.0, spent_before=2.0)
    asyncio.run(runner.run(num_steps=0))
    assert runner.stop_reason == "api_budget"
    assert (tmp_path / "out" / BUDGET_STOP_FILE).is_file()
    assert len(list_snapshots(tmp_path / "out" / "snapshots")) == 1
    runner.db.conn.close()


def test_the_tuna_runner_starts_due_snapshots_in_its_main_loop(tmp_path, monkeypatch):
    runner = make_runner(TunaEvolutionRunner, tmp_path)
    runner.completed_generations = runner.next_generation_to_submit = 1
    checked = []
    monkeypatch.setattr(runner.snapshots, "start_if_due", lambda: checked.append(runner.completed_generations))

    async def no_generation():
        pass

    async def generation_done(seconds):
        runner.completed_generations = runner.next_generation_to_submit = 2

    monkeypatch.setattr(runner, "_submit_new_generation", no_generation)
    monkeypatch.setattr(runner_module.asyncio, "sleep", generation_done)
    asyncio.run(runner.run(num_steps=1))
    assert checked == [1]  # the loop stops as soon as the last generation is done
    assert len(list_snapshots(tmp_path / "out" / "snapshots")) == 1
    runner.db.conn.close()


def test_the_synchronous_runner_starts_due_snapshots_in_its_main_loop(tmp_path, monkeypatch):
    runner = make_runner(EvolutionRunner, tmp_path)
    runner.completed_generations = runner.next_generation_to_submit = 4
    checked = []
    monkeypatch.setattr(runner.snapshots, "start_if_due", lambda: checked.append(runner.completed_generations))
    monkeypatch.setattr(runner, "_submit_new_job", lambda: None)

    def generation_done(seconds):
        runner.completed_generations = runner.next_generation_to_submit = 5

    monkeypatch.setattr(runner_module.time, "sleep", generation_done)
    runner.run()
    assert checked == [4]  # the loop stops as soon as the last generation is done
    assert len(list_snapshots(tmp_path / "out" / "snapshots")) == 1
    runner.db.conn.close()


def test_the_synchronous_runner_takes_a_last_snapshot_at_the_end_of_run(tmp_path):
    runner = make_runner(EvolutionRunner, tmp_path)
    runner.completed_generations = runner.evo_config.num_generations
    runner.run()
    assert len(list_snapshots(tmp_path / "out" / "snapshots")) == 1
    runner.db.conn.close()


# ==============================================================================
#       A run to read
# ==============================================================================

def llm_result(prompt, replies, system="You evolve programs."):
    """The `llm_result` of a conversation: the prompt, then the replies, with
    error feedback between them."""
    history = [{"role": "user", "content": prompt}]
    for index, reply in enumerate(replies):
        if index:
            history.append({"role": "user", "content": "The previous edit was not successful. Try again."})
        history.append({"role": "assistant", "content": reply})
    return {"content": replies[-1], "system_msg": system, "new_msg_history": history, "msg": history[-2]["content"]}


def patch_metadata(model, applied, evaluation, cost, replies, period=None, first_reply_status="valid_patch"):
    metadata = {
        "model_name": model,
        "patch_type": "diff",
        "patch_name": f"patch by {model}",
        "num_applied": applied,
        "api_costs": cost,
        "evaluation": evaluation,
        "first_reply_status": first_reply_status,
        "llm_result": llm_result("Improve the program.", replies),
    }
    if period is not None:
        metadata[MODEL_CHECKPOINT_METADATA_KEY] = {"period": period, "path": f"/checkpoints/period_{period}"}
    return metadata


OK = {"status": "ok", "error": None}


@pytest.fixture
def run_dir(tmp_path):
    """A run of two launches: generations 0 and 1 are complete, generation 2
    has one of its two programs. The second launch resumed at generation 2."""
    out = tmp_path / "run"
    db = ProgramDatabase(DatabaseConfig(db_path=str(out / "evolution_db.sqlite"), num_islands=2))
    # generation 0: the initial program, copied to the other island
    db.add(Program(id="init", code="x = 0\n", generation=0, correct=True, combined_score=1.0,
                   metadata={"api_costs": 0.5, "evaluation": OK}))
    db.add(Program(id="a", code="x = 1\n", generation=1, branch_id=0, correct=True, combined_score=2.0, parent_id="init",
                   public_metrics={"minimum_distance": 17, "ratio": float("nan")},
                   metadata=patch_metadata("local-m", 1, OK, 0.25, ["reply a"], period=0)))
    db.add(Program(id="b", code="x = 2\n", generation=1, branch_id=1, correct=False, combined_score=None, parent_id="init",
                   metadata=patch_metadata("gpt", 0, {"status": "invalid", "error": "bad"}, 0.1,
                                           ["bad reply b", "retry b"], first_reply_status="invalid_patch")))
    db.add(Program(id="c", code="x = 3\n", generation=2, branch_id=0, correct=True, combined_score=1.5, parent_id="a",
                   metadata=patch_metadata("local-m", 1, OK, 0.0, ["reply c"], period=1)))
    # as `TunaEvolutionRunner` stamps it, for a task without a fingerprint
    db.set_metadata_value(FINGERPRINT_METADATA_KEY, None)
    db.conn.close()

    write_experiment_config(
        out,
        EvolutionConfig(num_generations=10, num_branches_per_generation=2, max_api_cost=5),
        DatabaseConfig(num_islands=2, snapshot_interval_minutes=10),
    )
    launches = [
        {"launch": 0, "time": "2026-12-31T10:00:00+00:00", "resumed": False, "first_generation": 0,
         "entry_point": "main.py", "config": None},
        {"launch": 1, "time": "2026-12-31T12:00:00+00:00", "resumed": True, "first_generation": 2,
         "entry_point": "main.py", "config": "launches/001/config.yaml"},
    ]
    (out / LAUNCHES_FILE).write_text("".join(json.dumps(line) + "\n" for line in launches) + '{"cut off')
    return out


def write_experiment_config(out, evo_config, db_config):
    """`experiment_config.yaml` as the runners write it (`_save_experiment_config`)."""
    config = {"evolution_config": asdict(evo_config), "database_config": asdict(db_config)}
    (out / "experiment_config.yaml").write_text(yaml.dump(config, default_flow_style=False, indent=2))


def snapshot_run(run_dir, taken_at=datetime(2026, 12, 31, 14, 5, 12, tzinfo=timezone.utc)):
    return take_snapshot(run_dir / "evolution_db.sqlite", run_dir / "snapshots", keep=3, taken_at=taken_at).path


# ==============================================================================
#       tuna_status
# ==============================================================================

def test_the_status_of_a_run(run_dir):
    snapshot = snapshot_run(run_dir)
    now = datetime(2026, 12, 31, 14, 8, 12, tzinfo=timezone.utc)
    state = status.collect_status(Run.read(run_dir), snapshot, now=now)

    assert state["snapshot"]["age_seconds"] == 180 and state["snapshot"]["interval_minutes"] == 10
    assert state["generations"] == {"completed": 2, "newest": 2, "total": 10}
    assert state["launch"]["index"] == 1 and state["launch"]["first_generation"] == 2
    # the copy of the initial program on the other island isn't counted
    assert state["programs"] == {"evaluated": 4, "correct": 3}
    assert state["best"]["program_id"] == "a" and state["best"]["combined_score"] == 2.0
    assert state["best"]["public_metrics"]["minimum_distance"] == 17
    # the copy costs nothing
    assert state["cost"] == {"estimated": 0.85, "max_api_cost": 5}
    assert state["model_checkpoint"] == {"period": 1, "path": "/checkpoints/period_1"}
    assert state["models"] == [
        {"model": "gpt", "programs": 1, "applied": 0, "correct": 0, "mean_score": None},
        {"model": "local-m", "programs": 2, "applied": 2, "correct": 2, "mean_score": 1.75},
    ]
    assert state["failed_evaluations"] == {"programs": 4, "by_status": {"invalid": 1}}
    assert state["stop"] is None
    json.dumps(state, allow_nan=False)

    text = status.format_status(state)
    assert "Snapshot  2026-12-31 14:05 UTC (3 min ago, every 10 min)" in text
    assert "Progress  2 of 10 generations completed, launch 1 (resumed at generation 2)" in text
    assert "Programs  4 evaluated, 3 correct" in text
    assert "Best      2 at generation 1 (a), minimum_distance 17" in text
    assert "Cost      $0.85 of $5.00" in text
    assert "Period    1" in text
    assert "Failed evaluations, last 4" in text and "invalid 1" in text
    [local] = [line for line in text.splitlines() if "local-m" in line]
    assert local.split() == ["local-m", "2", "2", "2", "1.750"]


def test_the_status_reports_an_early_stop_and_whether_it_is_older_than_the_last_launch(run_dir):
    snapshot = snapshot_run(run_dir)
    stop_file = run_dir / BUDGET_STOP_FILE
    stop_file.write_text(json.dumps({"reason": "api_budget", "message": "API cost cap reached."}))
    state = status.collect_status(Run.read(run_dir), snapshot)
    assert state["stop"] == {"reason": "api_budget", "message": "API cost cap reached.",
                             "file": BUDGET_STOP_FILE, "before_last_launch": False}
    assert "Stopped   api_budget (budget_stop.json): API cost cap reached." in status.format_status(state)

    before = datetime(2026, 12, 31, 11, 0, tzinfo=timezone.utc).timestamp()
    os.utime(stop_file, (before, before))
    state = status.collect_status(Run.read(run_dir), snapshot)
    assert state["stop"]["before_last_launch"]
    assert "[before the last launch]" in status.format_status(state)


def test_a_database_without_a_run_fingerprint_is_counted_as_the_synchronous_runner_counts(run_dir):
    connection = sqlite3.connect(run_dir / "evolution_db.sqlite")
    connection.execute("DELETE FROM metadata_store WHERE key = ?", (FINGERPRINT_METADATA_KEY,))
    connection.commit()
    connection.close()
    # one program is enough: generation 2 counts, though it has 1 of its 2 branches
    state = status.collect_status(Run.read(run_dir), snapshot_run(run_dir))
    assert state["generations"]["completed"] == 3


def test_the_status_reads_metadata_with_nan(run_dir):
    """`json.dumps` writes NaN, which SQLite's `json_valid` rejects: such
    metadata is read as the runner and `tuna_export` read it."""
    connection = sqlite3.connect(run_dir / "evolution_db.sqlite")
    rows = connection.execute("SELECT id, metadata FROM programs").fetchall()
    for program_id, text in rows:
        metadata = json.loads(text)
        metadata["novelty"] = float("nan")
        connection.execute("UPDATE programs SET metadata = ? WHERE id = ?", (json.dumps(metadata), program_id))
    connection.commit()
    assert connection.execute("SELECT count(*) FROM programs WHERE json_valid(metadata)").fetchone()[0] == 0
    connection.close()

    state = status.collect_status(Run.read(run_dir), snapshot_run(run_dir))
    # the island copy is still left out, the costs and models still read
    assert state["programs"] == {"evaluated": 4, "correct": 3}
    assert state["cost"]["estimated"] == 0.85
    assert [row["model"] for row in state["models"]] == ["gpt", "local-m"]
    assert state["failed_evaluations"]["by_status"] == {"invalid": 1}
    assert state["model_checkpoint"]["period"] == 1


def test_completed_generations_are_counted_as_the_runners_count_them():
    counts = {0: 2, 1: 2, 2: 1, 3: 2}
    assert status.completed_generations(counts, 0, 2, 2, all_branches=True) == 2
    # a generation left incomplete by an earlier process counts as complete
    assert status.completed_generations(counts, 3, 2, 2, all_branches=True) == 4
    assert status.completed_generations(counts, 0, None, 2, all_branches=True) is None
    # the synchronous runner: one program is enough
    assert status.completed_generations({0: 2, 1: 1, 3: 1}, 0, None, None, all_branches=False) == 2
    assert status.completed_generations({}, 0, 2, 2, all_branches=True) == 0


def test_the_status_command(run_dir, capsys):
    assert status.main([str(run_dir)]) == 1
    assert capsys.readouterr().err == (
        f"No database snapshot in {run_dir / 'snapshots'}: tuna_status reads snapshots only.\n"
        "Enable them with db_config.snapshot_interval_minutes=<minutes>.\n"
    )
    snapshot_run(run_dir, taken_at=datetime(2026, 12, 31, 14, 0, tzinfo=timezone.utc))
    newest = snapshot_run(run_dir)
    assert status.main([str(run_dir), "--json"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["snapshot"]["path"] == str(newest)
    assert status.main([str(run_dir)]) == 0
    assert capsys.readouterr().out.startswith(f"Run       {run_dir}\n")
    assert status.main([str(run_dir / "missing")]) == 2


def test_the_status_reads_the_snapshot_folder_of_the_last_launch(run_dir, capsys):
    write_experiment_config(
        run_dir,
        EvolutionConfig(num_generations=10, num_branches_per_generation=2),
        DatabaseConfig(num_islands=2, snapshot_interval_minutes=10, snapshot_dir="elsewhere"),
    )
    take_snapshot(run_dir / "evolution_db.sqlite", run_dir / "elsewhere", keep=3)
    assert status.main([str(run_dir), "--json"]) == 0
    assert "/elsewhere/" in json.loads(capsys.readouterr().out)["snapshot"]["path"]


def test_the_settings_are_those_the_runner_used(tmp_path):
    """Read from the `experiment_config.yaml` a real runner writes: with the
    class defaults, tuples and Python objects (read as lists and `None`)."""
    from shinka.llm import AsymmetricUCB

    runner = make_runner(TunaEvolutionRunner, tmp_path)
    runner.db.conn.close()
    settings = Run.read(tmp_path / "out").settings
    assert settings.num_generations == 5 and settings.snapshot_interval_minutes == 60
    # not set by `make_runner`: the class defaults
    assert settings.num_branches_per_generation == EvolutionConfig().num_branches_per_generation
    assert settings.num_islands == DatabaseConfig().num_islands
    assert settings.snapshot_dir is None and settings.max_api_cost is None

    write_experiment_config(
        tmp_path / "out",
        EvolutionConfig(num_generations=7, patch_types=("diff",),
                        llm_dynamic_selection=AsymmetricUCB(arm_names=["a", "b"])),
        DatabaseConfig(snapshot_interval_minutes=5),
    )
    assert "!!python" in (tmp_path / "out" / "experiment_config.yaml").read_text()
    settings = Run.read(tmp_path / "out").settings
    assert (settings.num_generations, settings.snapshot_interval_minutes) == (7, 5)


def test_without_settings_or_launch_records_the_status_says_what_it_knows(run_dir):
    (run_dir / LAUNCHES_FILE).unlink()
    (run_dir / "experiment_config.yaml").unlink()
    run = Run.read(run_dir)
    assert run.settings.num_generations is None
    state = status.collect_status(run, snapshot_run(run_dir))
    assert state["launch"] is None and state["generations"]["completed"] is None
    text = status.format_status(state)
    assert "newest generation 2 of ?, no launch record" in text and "(no cap)" in text


# ==============================================================================
#       tuna_export
# ==============================================================================

def exported(capsys, *args):
    assert export.main(list(args)) == 0
    return [json.loads(line) for line in capsys.readouterr().out.splitlines()]


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def test_the_export_of_a_run(run_dir, capsys):
    snapshot_run(run_dir)
    records = exported(capsys, str(run_dir))
    assert [record["program_id"] for record in records] == ["init", "a", "b", "c"]
    assert [record["launch"] for record in records] == [0, 0, 0, 1]
    init, a, b, c = records

    assert a["model_name"] == "local-m" and a["patch_type"] == "diff" and a["patch_name"] == "patch by local-m"
    assert (a["period"], b["period"]) == (0, None)
    assert a["public_metrics"] == {"minimum_distance": 17, "ratio": None}
    assert b["evaluation"] == {"status": "invalid", "error": "bad"} and b["combined_score"] is None
    assert (init["cost"], a["cost"]) == (0.5, 0.25)
    assert a["code_sha256"] == sha256("x = 1\n") and "code" not in a
    # the initial program has no conversation
    assert init["prompt_sha256"] is None and init["first_reply_sha256"] is None

    # a valid first reply produced the code; b's failed first, then a retry did
    assert a["first_reply_sha256"] == a["final_reply_sha256"] == sha256("reply a")
    assert (b["first_reply_sha256"], b["final_reply_sha256"]) == (sha256("bad reply b"), sha256("retry b"))
    assert a["prompt_sha256"] == b["prompt_sha256"] == c["prompt_sha256"]


def test_a_snapshot_loads_into_a_data_frame(run_dir):
    from shinka.utils import load_programs_to_df

    frame = load_programs_to_df(str(snapshot_run(run_dir))).set_index("id")
    # with the copy of the initial program
    assert len(frame) == 5 and frame.loc["a", "period"] == 0
    assert frame.loc["b", "evaluation_status"] == "invalid"


def test_the_prompt_hash_matches_the_prompt_of_the_dpo_dataset(run_dir, capsys):
    from shinka.train.dataset import extract_samples

    snapshot_run(run_dir)
    by_id = {record["program_id"]: record for record in exported(capsys, str(run_dir))}
    db = ProgramDatabase(DatabaseConfig(db_path=str(run_dir / "evolution_db.sqlite")), read_only=True)
    a, b = db.get("a"), db.get("b")
    db.conn.close()
    chosen, rejected = extract_samples(a).final, extract_samples(b).failed_first
    # as a pair of the dataset holds them
    assert by_id["a"]["prompt_sha256"] == prompt_sha256([message.to_dict() for message in chosen.prompt])
    assert by_id["b"]["prompt_sha256"] == prompt_sha256([message.to_dict() for message in rejected.prompt])
    assert by_id["a"]["first_reply_sha256"] == sha256(chosen.response.content)
    assert by_id["b"]["first_reply_sha256"] == sha256(rejected.response.content)


def test_the_export_of_the_improvements(run_dir, capsys):
    snapshot_run(run_dir)
    records = exported(capsys, str(run_dir), "--improvements")
    assert [(record["program_id"], record["combined_score"]) for record in records] == [("init", 1.0), ("a", 2.0)]


def test_the_export_to_a_file_with_the_code(run_dir, capsys):
    snapshot_run(run_dir)
    output = run_dir / "programs.jsonl"
    assert export.main([str(run_dir), "--with-code", "-o", str(output)]) == 0
    assert "Exported 4 program(s)" in capsys.readouterr().err
    records = [json.loads(line) for line in output.read_text().splitlines()]
    assert [record["code"] for record in records] == ["x = 0\n", "x = 1\n", "x = 2\n", "x = 3\n"]
    assert not list(run_dir.glob(".programs.jsonl*"))


def test_the_export_needs_a_snapshot_or_a_database(run_dir, capsys):
    assert export.main([str(run_dir)]) == 1
    assert "tuna_export reads snapshots only" in capsys.readouterr().err
    assert export.main([str(run_dir), "--db", str(run_dir / "missing.sqlite")]) == 2


def test_the_export_of_a_live_database_is_allowed_with_a_warning(run_dir, capsys):
    # a running run: its database is open, with a -wal file beside it
    db = ProgramDatabase(DatabaseConfig(db_path=str(run_dir / "evolution_db.sqlite")))
    db.add(Program(id="d", code="x = 4\n", generation=2, branch_id=1, correct=False))
    assert (run_dir / "evolution_db.sqlite-wal").exists()
    try:
        assert export.main([str(run_dir), "--db", str(run_dir / "evolution_db.sqlite")]) == 0
        captured = capsys.readouterr()
    finally:
        db.conn.close()
    assert "may be the live database of a running run" in captured.err
    assert [json.loads(line)["program_id"] for line in captured.out.splitlines()] == ["init", "a", "b", "c", "d"]


# ==============================================================================
#       Packaging
# ==============================================================================

def test_the_commands_load_neither_the_runner_nor_heavy_libraries():
    heavy = ["shinka.core.runner", "shinka.database.dbase", "shinka.llm", "pandas", "numpy", "openai",
             "torch", "hydra", "omegaconf"]
    code = (
        "import sys, shinka.cli.status, shinka.cli.export; "
        f"print([name for name in {heavy!r} if name in sys.modules])"
    )
    completed = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                               cwd=Path(__file__).resolve().parents[1])
    assert completed.stdout.strip() == "[]"


# ==============================================================================
#       The web UI (shinka_visualize)
# ==============================================================================

def listed_databases(search_root, include_snapshots):
    from shinka.webui.visualization import DatabaseRequestHandler

    # the handler without a connection: only the listing is exercised
    handler = DatabaseRequestHandler.__new__(DatabaseRequestHandler)
    handler.search_root = str(search_root)
    handler.include_snapshots = include_snapshots
    sent = []
    handler.send_json_response = sent.append
    handler.handle_list_databases()
    [databases] = sent
    return sorted(database["actual_path"] for database in databases)


@pytest.mark.parametrize("include_snapshots", [False, True])
def test_the_web_ui_lists_snapshots_only_when_asked(tmp_path, include_snapshots):
    run_dir = tmp_path / "run"
    (run_dir / "snapshots").mkdir(parents=True)
    (run_dir / "evolution_db.sqlite").touch()
    (run_dir / "snapshots" / "evolution_db.20261231T140512Z.sqlite").touch()
    # a snapshot in a folder of its own (db_config.snapshot_dir)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "elsewhere" / "evolution_db.20261231T150000Z.sqlite").touch()

    expected = ["run/evolution_db.sqlite"]
    if include_snapshots:
        expected += ["elsewhere/evolution_db.20261231T150000Z.sqlite",
                     "run/snapshots/evolution_db.20261231T140512Z.sqlite"]
    assert listed_databases(tmp_path, include_snapshots) == sorted(expected)


@pytest.mark.parametrize("argv, expected", [
    ([], False),
    (["--include-snapshots"], True),
    (["--exclude-snapshots"], False),
])
def test_the_web_ui_snapshot_flags(monkeypatch, tmp_path, argv, expected):
    import shinka.webui.visualization as visualization

    started = {}

    class FakeThread:
        def __init__(self, target, args, daemon):
            started["args"] = args

        def start(self):
            raise KeyboardInterrupt  # stop main() before it serves

    monkeypatch.setattr(visualization.threading, "Thread", FakeThread)
    monkeypatch.setattr(sys, "argv", ["shinka_visualize", str(tmp_path), *argv])
    with pytest.raises(KeyboardInterrupt):
        visualization.main()
    assert started["args"][-1] is expected


def test_the_web_ui_snapshot_flags_are_exclusive(monkeypatch, tmp_path):
    import shinka.webui.visualization as visualization

    monkeypatch.setattr(sys, "argv", ["shinka_visualize", str(tmp_path), "--include-snapshots", "--exclude-snapshots"])
    with pytest.raises(SystemExit):
        visualization.main()
