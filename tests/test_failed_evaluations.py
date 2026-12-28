"""Tests of failed evaluations: a program whose evaluation failed has no score
(`None`, never a made-up 0.0) and a recorded reason, and it is never treated
as a good program, whatever the range of the objective."""
import asyncio
import json
import logging
import subprocess
import sys
import time
import uuid

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

import shinka.database.dbase as dbase
import shinka.launch.slurm as slurm
from shinka.core.runner import classify_job_results
from shinka.core.wrap_eval import run_shinka_eval
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.database.evaluation import (
    EVALUATION_METADATA_KEY,
    STATUS_CANCELLED,
    STATUS_INVALID,
    STATUS_NO_RESULT,
    STATUS_OK,
    STATUS_TIMEOUT,
    STATUS_TIMEOUT_SUSPECTED,
    classify_evaluation,
    evaluation_error,
    evaluation_status,
)
from shinka.prompts import construct_individual_program_msg, perf_str, program_perf_str
from shinka.train.dataset import build_dpo_dataset, chosen_score_threshold
from shinka.launch import JobScheduler, LocalJobConfig
from shinka.launch.local import monitor as monitor_local
from shinka.launch.local import submit as submit_local
from shinka.utils import load_results
from shinka.utils.load_df import get_path_to_best_node

CODE = "def f():\n    return 1\n"

# scores of correct programs for objectives of different ranges
OBJECTIVES = {
    "negative": [-10.0, -7.5, -3.0, -1.0],
    "max_zero": [-4.0, -2.0, -0.5, 0.0],
    "positive": [1.0, 2.5, 7.0, 10.0],
}


def results(correct=None, metrics=None, timed_out=False, cancelled=False):
    """Results as the job monitors return them (None: the file is missing,
    or for the flags: unknown)."""
    return {
        "correct": correct,
        "metrics": metrics,
        "stdout_log": "",
        "stderr_log": "",
        "timed_out": timed_out,
        "cancelled": cancelled,
    }


TIME_LIMIT = 100.0
NEAR_LIMIT = 99.0

# every way an evaluation can fail, with how long it ran; the evaluator of the
# invalid one even reports a huge score, which must not be kept
FAILED_RESULTS = {
    STATUS_INVALID: (results({"correct": False, "error": "points outside the square"}, {"combined_score": 1e9}), 5.0),
    # known not to be killed: no timeout, however close to the limit
    STATUS_NO_RESULT: (results(), NEAR_LIMIT),
    # known to be killed for the limit: a timeout, however long it ran
    STATUS_TIMEOUT: (results(timed_out=True), 5.0),
    # unknown (e.g. Slurm without accounting) and near the limit
    STATUS_TIMEOUT_SUSPECTED: (results(timed_out=None, cancelled=None), NEAR_LIMIT),
    STATUS_CANCELLED: (results(cancelled=True), 5.0),
}


def ok_results(score):
    return results({"correct": True, "error": None}, {"combined_score": score, "public": {"m": score}})


def program_from_results(job_results, wall_seconds, generation, **kwargs):
    """A program built from evaluation results, like the runner builds them."""
    outcome = classify_evaluation(job_results, wall_seconds, TIME_LIMIT)
    return Program(
        id=str(uuid.uuid4()),
        code=CODE,
        generation=generation,
        correct=outcome.correct,
        combined_score=outcome.combined_score,
        public_metrics=outcome.public_metrics,
        metadata={EVALUATION_METADATA_KEY: outcome.metadata(), **kwargs.pop("metadata", {})},
        **kwargs,
    )


# ==============================================================================
#       Classification of evaluation outcomes
# ==============================================================================

def test_successful_evaluation_has_a_score():
    outcome = classify_evaluation(ok_results(-3.0), 1.0, TIME_LIMIT)
    assert outcome.status == STATUS_OK and outcome.correct
    assert outcome.combined_score == -3.0 and outcome.error is None
    assert outcome.public_metrics == {"m": -3.0}


def test_zero_is_a_valid_score():
    outcome = classify_evaluation(ok_results(0), 1.0)
    assert outcome.status == STATUS_OK and outcome.combined_score == 0.0


def test_invalid_program_has_no_score_and_the_error():
    outcome = classify_evaluation(*FAILED_RESULTS[STATUS_INVALID], TIME_LIMIT)
    assert outcome.status == STATUS_INVALID and not outcome.correct
    assert outcome.combined_score is None
    assert outcome.error == "points outside the square"


def test_invalid_program_falls_back_to_validation_errors():
    outcome = classify_evaluation(
        results({"correct": False, "error": None}, {"all_validation_errors": ["a", "b"]})
    )
    assert outcome.status == STATUS_INVALID and outcome.error == "a; b"


def test_invalid_program_always_has_an_error():
    outcome = classify_evaluation(results({"correct": False}, {}))
    assert outcome.status == STATUS_INVALID and outcome.error


@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), "1.0", True])
def test_correct_program_without_finite_score_is_invalid(score):
    metrics = {} if score is None else {"combined_score": score}
    outcome = classify_evaluation(results({"correct": True}, metrics))
    assert outcome.status == STATUS_INVALID and not outcome.correct
    assert outcome.combined_score is None and "combined_score" in outcome.error


@pytest.mark.parametrize("status", [STATUS_NO_RESULT, STATUS_TIMEOUT, STATUS_TIMEOUT_SUSPECTED, STATUS_CANCELLED])
def test_job_without_results_has_no_score_and_a_reason(status):
    outcome = classify_evaluation(*FAILED_RESULTS[status], TIME_LIMIT)
    assert outcome.status == status and not outcome.correct
    assert outcome.combined_score is None and outcome.error


def test_known_timeout_does_not_depend_on_the_run_time():
    for wall_seconds in [1.0, NEAR_LIMIT, 1e6]:
        outcome = classify_evaluation(results(timed_out=True), wall_seconds, TIME_LIMIT)
        assert outcome.status == STATUS_TIMEOUT and "time limit" in outcome.error
    assert classify_evaluation(results(timed_out=True), None, None).status == STATUS_TIMEOUT


def test_job_known_not_killed_is_never_suspected_of_timing_out():
    for wall_seconds in [1.0, NEAR_LIMIT, 1e6]:
        assert classify_evaluation(results(), wall_seconds, TIME_LIMIT).status == STATUS_NO_RESULT


def test_unknown_timeout_falls_back_to_the_run_time():
    unknown = results(timed_out=None, cancelled=None)
    assert classify_evaluation(unknown, NEAR_LIMIT, TIME_LIMIT).status == STATUS_TIMEOUT_SUSPECTED
    assert classify_evaluation(unknown, 10.0, TIME_LIMIT).status == STATUS_NO_RESULT
    assert classify_evaluation(unknown, 1e6, None).status == STATUS_NO_RESULT
    assert classify_evaluation(None, 1e6, TIME_LIMIT).status == STATUS_TIMEOUT_SUSPECTED


def test_cancellation_is_not_a_timeout():
    outcome = classify_evaluation(results(cancelled=True), NEAR_LIMIT, TIME_LIMIT)
    assert outcome.status == STATUS_CANCELLED and "cancelled" in outcome.error


def test_results_files_take_precedence_over_a_kill():
    job_results = ok_results(-2.0)
    job_results["timed_out"] = True
    outcome = classify_evaluation(job_results, NEAR_LIMIT, TIME_LIMIT)
    assert outcome.status == STATUS_OK and outcome.combined_score == -2.0
    assert outcome.metadata()["timed_out"] is True


def test_long_errors_are_truncated():
    outcome = classify_evaluation(results({"correct": False, "error": "x" * 10_000}, {}))
    assert len(outcome.error) <= 1000


def test_outcome_metadata():
    outcome = classify_evaluation(*FAILED_RESULTS[STATUS_INVALID], TIME_LIMIT)
    metadata = {EVALUATION_METADATA_KEY: outcome.metadata()}
    assert evaluation_status(metadata) == STATUS_INVALID
    assert evaluation_error(metadata) == "points outside the square"
    assert metadata[EVALUATION_METADATA_KEY]["wall_seconds"] == 5.0
    assert metadata[EVALUATION_METADATA_KEY]["timed_out"] is False
    assert metadata[EVALUATION_METADATA_KEY]["cancelled"] is False
    json.dumps(metadata)  # stored as JSON in the database
    assert evaluation_status({}) is None and evaluation_error(None) is None


def test_runner_classifies_with_the_scheduler_time_limit():
    class Scheduler:
        time_limit_seconds = 60

    unknown = results(timed_out=None, cancelled=None)
    assert classify_job_results(Scheduler(), unknown, 59.0).status == STATUS_TIMEOUT_SUSPECTED
    assert classify_job_results(Scheduler(), unknown, 10.0).status == STATUS_NO_RESULT
    assert classify_job_results(Scheduler(), results(), 59.0).status == STATUS_NO_RESULT


# ==============================================================================
#       Evaluation jobs: what they write and how it is loaded
# ==============================================================================

def test_job_that_wrote_nothing_is_no_result(tmp_path):
    loaded = load_results(str(tmp_path))
    assert loaded["correct"] is None and loaded["metrics"] is None
    assert loaded["timed_out"] is None and loaded["cancelled"] is None  # unknown here
    assert classify_evaluation(loaded, 1.0).status == STATUS_NO_RESULT


def local_scheduler(time_limit="00:00:01"):
    return JobScheduler("local", LocalJobConfig(eval_program_path="unused.py", time=time_limit))


def sleeping_job(tmp_path, seconds=30):
    return submit_local(str(tmp_path), [sys.executable, "-c", f"import time; time.sleep({seconds})"])


def test_local_job_killed_by_the_scheduler_is_a_timeout(tmp_path):
    scheduler = local_scheduler()
    process = sleeping_job(tmp_path)

    class Job:
        job_id = process
        start_time = time.time() - 5  # past the 1s limit
        generation = 1

    assert scheduler.check_job_status(Job()) is False  # killed, no longer running
    job_results = scheduler.get_job_results(process, str(tmp_path))
    assert job_results["timed_out"] is True and job_results["cancelled"] is False
    assert classify_evaluation(job_results, 5.0, scheduler.time_limit_seconds).status == STATUS_TIMEOUT


def test_local_job_killed_by_its_monitor_is_a_timeout(tmp_path):
    # the synchronous path (used for the initial program)
    process = sleeping_job(tmp_path)
    job_results = monitor_local(process, str(tmp_path), poll_interval=0.2, timeout="00:00:01")
    assert job_results["timed_out"] is True and job_results["cancelled"] is False
    assert classify_evaluation(job_results, 1.2, 1).status == STATUS_TIMEOUT


def test_cancelled_local_job(tmp_path):
    scheduler = local_scheduler(time_limit=None)
    process = sleeping_job(tmp_path)
    assert asyncio.run(scheduler.cancel_job_async(process)) is True
    job_results = scheduler.get_job_results(process, str(tmp_path))
    assert job_results["cancelled"] is True and job_results["timed_out"] is False
    assert classify_evaluation(job_results, 1.0).status == STATUS_CANCELLED


def test_crashed_local_job_near_its_limit_is_not_a_timeout(tmp_path):
    scheduler = local_scheduler(time_limit="00:01:00")
    process = submit_local(str(tmp_path), [sys.executable, "-c", "raise SystemExit(3)"])
    job_results = scheduler.get_job_results(process, str(tmp_path))
    assert job_results["timed_out"] is False and job_results["cancelled"] is False
    # even if the runner only noticed the end of the job near the limit
    assert classify_evaluation(job_results, 59.0, scheduler.time_limit_seconds).status == STATUS_NO_RESULT


class FakeSacct:
    """Stands in for `subprocess.run` of `sacct`."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def __call__(self, cmd, **kwargs):
        assert cmd[0] == "sacct"
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, BaseException):
            raise answer
        return subprocess.CompletedProcess(cmd, 0, stdout=answer, stderr="")


@pytest.mark.parametrize("state, expected", [
    ("TIMEOUT\n", {"timed_out": True, "cancelled": False}),
    ("CANCELLED by 1234\n", {"timed_out": False, "cancelled": True}),
    ("COMPLETED\n", {"timed_out": False, "cancelled": False}),
    ("FAILED\n", {"timed_out": False, "cancelled": False}),
    ("OUT_OF_MEMORY\n", {"timed_out": False, "cancelled": False}),
])
def test_slurm_termination_from_sacct(monkeypatch, state, expected):
    monkeypatch.setattr(slurm.subprocess, "run", FakeSacct(state))
    assert slurm.termination_from_state(slurm.get_job_end_state("123")) == expected


@pytest.mark.parametrize("answer", [
    FileNotFoundError("sacct"),
    subprocess.CalledProcessError(1, "sacct", stderr="accounting storage is disabled"),
    subprocess.TimeoutExpired("sacct", 30),
])
def test_slurm_termination_is_unknown_without_sacct(monkeypatch, answer):
    monkeypatch.setattr(slurm.subprocess, "run", FakeSacct(answer))
    assert slurm.termination_from_state(slurm.get_job_end_state("123")) == {"timed_out": None, "cancelled": None}


def test_sacct_is_retried_while_it_has_no_record(monkeypatch):
    monkeypatch.setattr(slurm, "SACCT_RETRY_SECONDS", 0)
    fake = FakeSacct("", "", "TIMEOUT\n")
    monkeypatch.setattr(slurm.subprocess, "run", fake)
    assert slurm.get_job_end_state("123") == "TIMEOUT" and fake.calls == 3

    fake = FakeSacct("")
    monkeypatch.setattr(slurm.subprocess, "run", fake)
    assert slurm.get_job_end_state("123") is None and fake.calls == slurm.SACCT_ATTEMPTS


def test_slurm_monitor_reports_the_termination(monkeypatch, tmp_path):
    monkeypatch.setattr(slurm, "get_job_status", lambda job_id: "")
    monkeypatch.setattr(slurm.subprocess, "run", FakeSacct("TIMEOUT\n"))
    job_results = slurm.monitor("123", str(tmp_path))
    assert job_results["timed_out"] is True
    assert classify_evaluation(job_results, 5.0, TIME_LIMIT).status == STATUS_TIMEOUT

    # the local fallback jobs of the Slurm launcher have no accounting
    assert slurm.get_job_end_state("local-abc") is None


def test_crashing_program_has_no_score(tmp_path):
    program_path = tmp_path / "program.py"
    program_path.write_text("def run(seed):\n    raise RuntimeError('boom')\n")
    results_dir = tmp_path / "results"
    metrics, correct, error = run_shinka_eval(str(program_path), str(results_dir), "run", num_runs=1)
    assert not correct and metrics["combined_score"] is None and "boom" in error

    outcome = classify_evaluation(load_results(str(results_dir)), 1.0)
    assert outcome.status == STATUS_INVALID and outcome.combined_score is None
    assert "boom" in outcome.error


def test_invalid_program_has_no_score_even_if_aggregation_scores_it(tmp_path):
    program_path = tmp_path / "program.py"
    program_path.write_text("def run(seed):\n    return -1\n")
    results_dir = tmp_path / "results"
    run_shinka_eval(
        str(program_path), str(results_dir), "run", num_runs=1,
        validate_fn=lambda result: (result >= 0, "negative"),
        aggregate_metrics_fn=lambda runs: {"combined_score": 0.0},
    )
    outcome = classify_evaluation(load_results(str(results_dir)), 1.0)
    assert outcome.status == STATUS_INVALID and outcome.combined_score is None
    assert "negative" in outcome.error


# ==============================================================================
#       Programs: a score if and only if correct
# ==============================================================================

def test_incorrect_program_has_no_score():
    program = Program(id="p", code=CODE, correct=False, combined_score=0.0)
    assert program.combined_score is None
    assert Program(id="q", code=CODE).combined_score is None


def test_correct_program_needs_a_finite_score():
    for score in [None, float("nan"), float("inf")]:
        with pytest.raises(ValueError):
            Program(id="p", code=CODE, correct=True, combined_score=score)


def test_program_from_database_row_types():
    program = Program(id="p", code=CODE, correct=1, combined_score=np.float64(-2))
    assert program.correct is True and program.combined_score == -2.0
    assert type(program.combined_score) is float
    assert Program.from_dict(program.to_dict()) == program


# ==============================================================================
#       Database: selection never picks a failed program
# ==============================================================================

@pytest.fixture
def make_database(monkeypatch):
    monkeypatch.setattr(dbase, "EmbeddingClient", lambda **kwargs: None)
    logging.disable(logging.INFO)
    yield lambda **kwargs: ProgramDatabase(DatabaseConfig(db_path=None, migration_interval=10**6, **kwargs))
    logging.disable(logging.NOTSET)


def populate(database, scores):
    """Adds an initial correct program, then per generation one correct
    program and one program of each kind of failure."""
    added = [program_from_results(ok_results(min(scores)), 1.0, 0)]
    database.add(added[0])
    for generation, score in enumerate(scores, start=1):
        programs = [program_from_results(ok_results(score), 1.0, generation)]
        programs += [program_from_results(*failed, generation) for failed in FAILED_RESULTS.values()]
        for program in programs:
            database.add(program)
        added += programs
    return added


def assert_scored(programs):
    for program in programs:
        assert program.correct and program.combined_score is not None
        assert evaluation_status(program.metadata) == STATUS_OK


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_failed_programs_are_stored_without_score(make_database, objective):
    database = make_database()
    populate(database, OBJECTIVES[objective])
    failed = [p for p in database.get_all_programs() if not p.correct]
    assert len(failed) == len(OBJECTIVES[objective]) * len(FAILED_RESULTS)
    for program in failed:
        assert program.combined_score is None
        assert evaluation_status(program.metadata) in FAILED_RESULTS
        assert evaluation_error(program.metadata)
    database.cursor.execute("SELECT COUNT(*) FROM programs WHERE correct = 0 AND combined_score IS NOT NULL")
    assert database.cursor.fetchone()[0] == 0


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_best_and_top_programs_are_correct(make_database, objective):
    database = make_database()
    populate(database, OBJECTIVES[objective])
    best = database.get_best_program()
    assert_scored([best])
    assert best.combined_score == max(OBJECTIVES[objective])

    for correct_only in [True, False]:
        top = database.get_top_programs(n=100, correct_only=correct_only)
        assert_scored(top)
        assert top[0].combined_score == max(OBJECTIVES[objective])


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_archive_only_holds_correct_programs(make_database, objective):
    database = make_database(archive_size=2)
    populate(database, OBJECTIVES[objective])
    database.cursor.execute("SELECT program_id FROM archive")
    archived = [database.get(row["program_id"]) for row in database.cursor.fetchall()]
    assert_scored(archived)
    # the archive keeps the best correct programs (the copies of the initial
    # program on the other islands may take it over its size)
    correct_scores = sorted(p.combined_score for p in database.get_all_programs() if p.correct)
    assert sorted(p.combined_score for p in archived) == correct_scores[-len(archived):]


@pytest.mark.parametrize("objective", OBJECTIVES)
@pytest.mark.parametrize("strategy", ["power_law", "weighted", "beam_search", "best_of_n"])
def test_parents_and_inspirations_are_correct(make_database, objective, strategy):
    np.random.seed(0)
    database = make_database(num_islands=2, archive_size=10, parent_selection_strategy=strategy)
    populate(database, OBJECTIVES[objective])
    for _ in range(20):
        parent, archive_inspirations, top_k_inspirations = database.sample()
        assert_scored([parent, *archive_inspirations, *top_k_inspirations])


# ==============================================================================
#       Readers of scores: prompts, DPO dataset, plots, summaries
# ==============================================================================

def test_prompt_shows_no_score_and_the_reason():
    program = program_from_results(*FAILED_RESULTS[STATUS_INVALID], 1)
    text = program_perf_str(program)
    assert "none" in text and "points outside the square" in text
    assert "0.00" not in text and "1000000000" not in text
    assert "points outside the square" in construct_individual_program_msg(program)


def test_prompt_shows_the_whole_score():
    assert perf_str(-1.25, {}) == "Combined score to maximize: -1.25"
    assert perf_str(0.5, {"a": 1.0, "b": "x"}) == "Combined score to maximize: 0.50\na: 1.00; b: x"


def dpo_program(job_results, wall_seconds, generation, branch_id):
    history = [
        {"role": "user", "content": f"improve the program (generation {generation})"},
        {"role": "assistant", "content": f"reply of generation {generation} branch {branch_id}"},
    ]
    return program_from_results(
        job_results, wall_seconds, generation, branch_id=branch_id,
        metadata={
            "llm_result": {"system_msg": "system", "new_msg_history": history},
            "first_reply_status": "valid_patch",
        },
    )


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_failed_programs_are_never_chosen_for_dpo(objective):
    scores = OBJECTIVES[objective]
    programs = []
    for generation in [1, 2]:
        branch_results = [(ok_results(score), 1.0) for score in scores] + list(FAILED_RESULTS.values())
        programs += [dpo_program(*r, generation, branch) for branch, r in enumerate(branch_results)]
    by_branch = {(p.generation, p.branch_id): p for p in programs}

    dataset = build_dpo_dataset(programs, percentile_threshold_for_chosen_program=0.0)
    assert len(dataset) > 0
    for row in dataset:
        chosen = by_branch[(row["generation"], row["chosen_branch_id"])]
        rejected = by_branch[(row["generation"], row["rejected_branch_id"])]
        assert_scored([chosen])
        if rejected.correct:
            assert rejected.combined_score < chosen.combined_score
    rejected_failures = {
        row["rejected_branch_id"] for row in dataset
        if not by_branch[(row["generation"], row["rejected_branch_id"])].correct
    }
    assert rejected_failures == {len(scores) + i for i in range(len(FAILED_RESULTS))}

    # the threshold only counts programs with a score
    assert chosen_score_threshold(programs, 0.0) == min(scores)
    assert chosen_score_threshold(programs, 1.0) == max(scores)


@pytest.mark.parametrize("objective", OBJECTIVES)
def test_path_to_best_node_ends_at_the_best_correct_program(objective):
    scores = OBJECTIVES[objective]
    rows = [{"id": "root", "parent_id": None, "correct": True, "combined_score": min(scores)}]
    for index, score in enumerate(scores):
        rows.append({"id": f"ok{index}", "parent_id": "root", "correct": True, "combined_score": score})
        rows.append({"id": f"failed{index}", "parent_id": "root", "correct": False, "combined_score": None})
    path = get_path_to_best_node(pd.DataFrame(rows))
    assert path.iloc[-1]["combined_score"] == max(scores)
    assert get_path_to_best_node(pd.DataFrame(rows[2::2])).empty  # no correct program


def test_lineage_tree_never_highlights_a_failed_program(monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import importlib

    module = importlib.import_module("shinka.plots.plot_lineage_tree")

    drawn = []
    real_draw = module.nx.draw_networkx_nodes

    def draw(G, pos, nodelist=None, node_shape="o", **kwargs):
        drawn.extend((node, node_shape) for node in nodelist or [])
        return real_draw(G, pos, nodelist=nodelist, node_shape=node_shape, **kwargs)

    monkeypatch.setattr(module.nx, "draw_networkx_nodes", draw)
    df = pd.DataFrame([
        {"id": "root", "parent_id": None, "generation": 0, "correct": True, "combined_score": -5.0, "patch_type": "init"},
        {"id": "ok", "parent_id": "root", "generation": 1, "correct": True, "combined_score": -1.0, "patch_type": "diff"},
        {"id": "failed", "parent_id": "root", "generation": 1, "correct": False, "combined_score": None, "patch_type": "diff"},
    ])
    original = df.copy()
    module.plot_lineage_tree(df)
    assert ("ok", "*") in drawn and ("failed", "x") in drawn
    pd.testing.assert_frame_equal(df, original)  # the caller's frame is left alone


def test_summary_reports_negative_best_and_failures(make_database):
    database = make_database()
    populate(database, OBJECTIVES["negative"])
    console = Console(record=True, width=250)
    database.print_summary(console=console)
    text = console.export_text()
    assert "Overall Best Score │ -1.00" in text
    total = len(database.get_all_programs())
    count = len(OBJECTIVES["negative"])  # one failure of each kind per generation
    for label in ["✗ Invalid", "✗ No result", "✗ Timeout ", "✗ Timeout?", "✗ Cancelled"]:
        assert any(
            label in line and f"{count} ({count / total * 100:.0f}%)" in line
            for line in text.splitlines()
        ), label
