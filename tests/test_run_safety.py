"""Tests of the run safeguards and resume fixes of `TunaEvolutionRunner`
(see `shinka.core.run_safety`): the cost cap and how costs are counted, the
circuit breaker, the run fingerprint, resuming a half-finished generation or
an empty database, and the copy of the best program."""
import asyncio
import json
import logging
import math
import uuid
from types import SimpleNamespace

import pytest

import shinka.core.runner as runner_module
import shinka.database.dbase as dbase
from shinka.core.run_safety import (
    BREAKER_STOP_FILE,
    BUDGET_STOP_FILE,
    FINGERPRINT_METADATA_KEY,
    CostLedger,
    RunFingerprintMismatch,
    cost_of_programs,
    failed_generations_streak,
    fingerprint_differences,
    normalize_fingerprint,
    program_cost,
    replace_with_copy,
)
from shinka.core.runner import (
    EvolutionConfig,
    PatchJob,
    ReadableSemaphore,
    TunaEvolutionRunner,
    program_dirname,
)
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.database.snapshots import DatabaseSnapshots
from shinka.llm.models.result import QueryResult

CODE = "def f():\n    return 1\n"


@pytest.fixture(autouse=True)
def no_embedding_client(monkeypatch):
    monkeypatch.setattr(dbase, "EmbeddingClient", lambda **kwargs: None)
    logging.disable(logging.INFO)
    yield
    logging.disable(logging.NOTSET)


def make_program(generation, correct=True, score=1.0, branch_id=0, metadata=None):
    return Program(
        id=str(uuid.uuid4()),
        code=CODE,
        generation=generation,
        branch_id=branch_id,
        correct=correct,
        combined_score=score if correct else None,
        metadata=dict(metadata or {}),
    )


def make_runner(tmp_path, num_islands=1, **evo_config):
    """A runner with a real database and configuration, without the LLM
    clients and the scheduler that `__init__` sets up."""
    evo_config.setdefault("num_generations", 10)
    evo_config.setdefault("num_branches_per_generation", 3)
    runner = TunaEvolutionRunner.__new__(TunaEvolutionRunner)
    runner.evo_config = EvolutionConfig(**evo_config)
    runner.results_dir = tmp_path
    runner.db = ProgramDatabase(
        DatabaseConfig(
            db_path=str(tmp_path / "evolution_db.sqlite"),
            num_islands=num_islands,
            migration_interval=10**6,
        )
    )
    runner.logger = logging.getLogger("test")
    runner.verbose = False
    runner.best_program_id = None
    runner.running_jobs = []
    runner.stop_reason = None
    runner.semaphore = ReadableSemaphore(runner.evo_config.max_parallel_jobs)
    runner.embedding = None
    runner.snapshots = DatabaseSnapshots.from_config(runner.db.config, tmp_path)
    return runner


def add_generation(db, generation, num_programs, correct=True, metadata=None):
    for branch_id in range(num_programs):
        db.add(make_program(generation, correct=correct, branch_id=branch_id, metadata=metadata))


# ==============================================================================
#       Helpers
# ==============================================================================

def test_program_dirname_pads_branch_ids_except_generation_0():
    assert program_dirname(3, 4, 10) == "gen_3_branch_4"
    assert program_dirname(3, 4, 11) == "gen_3_branch_04"
    assert program_dirname(3, 10, 11) == "gen_3_branch_10"
    assert program_dirname(0, 0, 11) == "gen_0_branch_0"


def test_program_cost_skips_island_copies_and_invalid_values():
    metadata = {"api_costs": 1.0, "embed_cost": 0.25, "novelty_cost": None, "meta_cost": "x", "other": 9.0}
    assert program_cost(metadata) == 1.25
    assert program_cost({"api_costs": float("nan"), "embed_cost": -1.0}) == 0.0
    assert program_cost({**metadata, "_is_island_copy": True}) == 0.0
    texts = [json.dumps(metadata), None, "not json", json.dumps({"meta_cost": 0.5})]
    assert cost_of_programs(texts) == 1.75


def test_cost_ledger():
    ledger = CostLedger(max_cost=2.0, spent_before=0.5)
    ledger.charge("api", 1.0)
    ledger.charge("embedding", float("nan"))
    ledger.charge("meta", -3.0)
    assert ledger.total == 1.5 and not ledger.exhausted()
    ledger.charge("novelty", 0.5)
    assert ledger.exhausted()
    assert ledger.snapshot()["spent_this_process_by_kind"]["novelty"] == 0.5
    with pytest.raises(ValueError):
        ledger.charge("unknown", 1.0)
    with pytest.raises(ValueError):
        CostLedger(max_cost=0)
    assert not CostLedger().exhausted()


def test_fingerprint_differences():
    stored = {"objective": "max", "n": 50, "time_limit": "00:10:00"}
    assert fingerprint_differences(stored, dict(stored)) == []
    differences = fingerprint_differences(stored, {"objective": "max", "n": 51, "q": 0.9})
    assert differences == [
        "n: 50 in the database, 51 in the configuration",
        "q: (absent) in the database, 0.9 in the configuration",
        "time_limit: \"00:10:00\" in the database, (absent) in the configuration",
    ]
    assert fingerprint_differences(stored, None)
    assert fingerprint_differences(None, None) == []


def test_fingerprint_from_omegaconf_is_plain_json():
    from omegaconf import OmegaConf

    fingerprint = normalize_fingerprint(OmegaConf.create({"n": 50, "nested": {"q": 0.98}}))
    assert fingerprint == {"n": 50, "nested": {"q": 0.98}}
    assert type(fingerprint) is dict
    config = EvolutionConfig(run_fingerprint=OmegaConf.create({"n": 50}))
    assert type(config.run_fingerprint) is dict
    with pytest.raises(ValueError):
        normalize_fingerprint(["not", "a", "mapping"])


def test_evolution_config_validates_the_safeguards():
    with pytest.raises(ValueError):
        EvolutionConfig(max_api_cost=0)
    with pytest.raises(ValueError):
        EvolutionConfig(max_failed_generations=0)


def test_failed_generations_streak():
    assert failed_generations_streak([]) == 0
    assert failed_generations_streak([False, False, True, False]) == 2
    assert failed_generations_streak([True, False]) == 0


def test_replace_with_copy(tmp_path):
    source, target = tmp_path / "source", tmp_path / "best"
    source.mkdir()
    (source / "main.py").write_text("new")
    target.mkdir()
    (target / "main.py").write_text("old")
    (target / "stale.txt").write_text("stale")

    replace_with_copy(source, target)
    assert (target / "main.py").read_text() == "new"
    assert not (target / "stale.txt").exists()
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best", "source"]


def test_replace_with_copy_recovers_from_an_interrupted_swap(tmp_path):
    """A crash between the two renames leaves no `best/`, the old one aside,
    and maybe a staging folder: the next call starts by putting it back."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "main.py").write_text("new")
    previous = tmp_path / ".best.previous"
    previous.mkdir()
    (previous / "main.py").write_text("old")
    (tmp_path / ".best.staging").mkdir()

    replace_with_copy(source, tmp_path / "best")
    assert (tmp_path / "best" / "main.py").read_text() == "new"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["best", "source"]


# ==============================================================================
#       Score sort
# ==============================================================================

def test_best_program_fallback_ranks_a_score_of_zero_first(tmp_path):
    """Without a tracked best program id, the best program is found by sorting:
    a correct score of exactly 0.0 is the best one, not the worst."""
    db = make_runner(tmp_path).db
    for score in [-2.0, 0.0, -1.0]:
        db.add(make_program(1, score=score))
    db.best_program_id = None
    assert db.get_best_program().combined_score == 0.0


# ==============================================================================
#       Path to the best program
# ==============================================================================

def make_program_folder(runner, generation, branch_id, content):
    folder = runner._program_dir(generation, branch_id)
    folder.mkdir(parents=True)
    (folder / "main.py").write_text(content)


def test_best_program_is_copied_from_its_padded_folder(tmp_path):
    runner = make_runner(tmp_path, num_branches_per_generation=12)
    make_program_folder(runner, 0, 0, "initial")
    runner.db.add(make_program(0, score=1.0))
    runner._update_best_solution()
    assert (tmp_path / "best" / "main.py").read_text() == "initial"

    make_program_folder(runner, 1, 4, "branch 4")
    runner.db.add(make_program(1, score=2.0, branch_id=4))
    runner._update_best_solution()
    assert (tmp_path / "gen_1_branch_04").is_dir()
    assert (tmp_path / "best" / "main.py").read_text() == "branch 4"


def test_missing_folder_of_the_best_program_is_a_warning(tmp_path, caplog):
    runner = make_runner(tmp_path)
    make_program_folder(runner, 0, 0, "initial")
    runner.db.add(make_program(0, score=1.0))
    runner._update_best_solution()

    runner.db.add(make_program(1, score=2.0, branch_id=2))
    logging.disable(logging.NOTSET)
    with caplog.at_level(logging.WARNING):
        runner._update_best_solution()
    assert "is missing" in caplog.text
    # the previous best program is kept
    assert (tmp_path / "best" / "main.py").read_text() == "initial"


# ==============================================================================
#       Resuming
# ==============================================================================

def test_empty_database_starts_a_new_run(tmp_path):
    runner = make_runner(tmp_path)
    assert runner._resume_or_start(resuming_run=True) is False
    assert runner.completed_generations == 0
    assert runner.next_generation_to_submit == 0
    assert runner._resume_boundary == 0


def test_generation_left_incomplete_by_an_earlier_process_counts_as_finished(tmp_path):
    runner = make_runner(tmp_path, num_branches_per_generation=3)
    add_generation(runner.db, 0, 1)
    add_generation(runner.db, 1, 3)
    add_generation(runner.db, 2, 1)  # the previous process died during generation 2

    assert runner._resume_or_start(resuming_run=True) is True
    assert runner.completed_generations == 3
    assert runner.next_generation_to_submit == 3

    # this process's own generations still need all their programs
    add_generation(runner.db, 3, 2)
    runner._update_completed_generations()
    assert runner.completed_generations == 3
    runner.db.add(make_program(3, branch_id=2))
    runner._update_completed_generations()
    assert runner.completed_generations == 4


# ==============================================================================
#       Costs
# ==============================================================================

def test_cost_is_rebuilt_from_the_database_without_island_copies(tmp_path):
    runner = make_runner(tmp_path, num_islands=3)
    # the initial program is copied to the 2 other islands, metadata included
    runner.db.add(make_program(0, metadata={"api_costs": 1.0, "embed_cost": 0.5}))
    runner.db.add(make_program(1, metadata={"api_costs": 2.0, "novelty_cost": 0.25, "meta_cost": 0.125}))
    assert len(runner.db.get_programs_by_generation(0)) == 3

    runner._resume_or_start(resuming_run=True)
    assert runner.cost_ledger.spent_before == 3.875
    assert runner.cost_ledger.spent_this_process == 0.0


class FakeLLM:
    """Replies that are never a valid patch, each costing `cost`."""

    def __init__(self, cost):
        self.cost = cost

    def get_kwargs(self):
        return {"model_name": "fake"}

    async def query(self, msg, system_msg, msg_history, llm_kwargs):
        history = msg_history + [{"role": "user", "content": msg}, {"role": "assistant", "content": "no patch"}]
        return QueryResult("no patch", msg, system_msg, history, "fake", {}, 0, 0, cost=self.cost)


def test_failed_patch_attempts_record_their_cost(tmp_path):
    runner = SimpleNamespace(
        evo_config=SimpleNamespace(
            num_generations=2, num_branches_per_generation=2, max_patch_attempts=3, language="python"
        ),
        llm=FakeLLM(cost=0.25),
        llm_selection=None,
        logger=logging.getLogger("test"),
        results_dir=str(tmp_path),
        lang_ext="py",
        verbose=False,
        cost_ledger=CostLedger(),
    )
    job = PatchJob(
        runner=runner,
        current_gen=1,
        branch_id=0,
        parent_program=SimpleNamespace(code=CODE),
        archive_programs=[],
        top_k_programs=[],
        system_msg="system",
        user_msg="user",
        patch_type="diff",
        meta_recommendations=(None, None, None),
    )
    asyncio.run(job._generate_patch(novelty_attempt_index=0))
    assert job.meta_patch_data["num_applied"] == 0
    assert job.meta_patch_data["api_costs"] == 0.75
    assert runner.cost_ledger.spent_by_kind["api"] == 0.75


class FakeEmbedding:
    def get_embedding(self, code):
        return [1.0, 0.0], 0.5


class FakeMetaSummarizer:
    """A meta-recommendation update that fails, after spending `cost`."""

    def __init__(self, cost):
        self.cost = cost
        self.evaluated_since_last_meta = []

    def should_update_meta(self, interval):
        return True

    def update_meta_memory(self, best_program):
        return None, self.cost

    def write_meta_output(self, results_dir):
        raise AssertionError("a failed update writes no output")


def test_embedding_and_meta_costs_are_charged_once_where_spent(tmp_path):
    """Charged when spent, recorded in the database once: a restart rebuilds
    exactly the total of the process that spent them."""
    runner = make_runner(tmp_path)
    runner._resume_or_start(resuming_run=False)
    runner.embedding = FakeEmbedding()
    runner.meta_summarizer = FakeMetaSummarizer(cost=0.125)

    exec_file = tmp_path / "main.py"
    exec_file.write_text(CODE)
    _, embed_cost = runner.get_code_embedding(str(exec_file))
    program = make_program(0, metadata={"api_costs": 0.0, "embed_cost": embed_cost})
    runner.db.add(program)
    runner._maybe_update_meta_memory(program)

    assert runner.cost_ledger.spent_by_kind["embedding"] == 0.5
    assert runner.cost_ledger.spent_by_kind["meta"] == 0.125
    assert runner.db.get(program.id).metadata["meta_cost"] == 0.125
    assert cost_of_programs(runner.db.get_all_program_metadata()) == runner.cost_ledger.total == 0.625


# ==============================================================================
#       Run fingerprint
# ==============================================================================

def stored_fingerprint(runner):
    text = runner.db.get_metadata_value(FINGERPRINT_METADATA_KEY)
    return json.loads(text) if text else None


def test_new_run_is_stamped_and_resumes_with_the_same_fingerprint(tmp_path):
    runner = make_runner(tmp_path, run_fingerprint={"objective": "max", "n": 50})
    runner._resume_or_start(resuming_run=False)
    assert stored_fingerprint(runner) == {"objective": "max", "n": 50}

    add_generation(runner.db, 0, 1)
    runner.evo_config = EvolutionConfig(run_fingerprint={"n": 50, "objective": "max"})
    assert runner._resume_or_start(resuming_run=True) is True


@pytest.mark.parametrize("current", [{"objective": "max", "n": 51}, None])
def test_resume_under_another_fingerprint_is_refused(tmp_path, current):
    runner = make_runner(tmp_path, run_fingerprint={"objective": "max", "n": 50})
    runner._resume_or_start(resuming_run=False)
    add_generation(runner.db, 0, 1)

    runner.evo_config = EvolutionConfig(run_fingerprint=current)
    with pytest.raises(RunFingerprintMismatch, match="allow_fingerprint_mismatch"):
        runner._resume_or_start(resuming_run=True)

    runner.evo_config = EvolutionConfig(run_fingerprint=current, allow_fingerprint_mismatch=True)
    assert runner._resume_or_start(resuming_run=True) is True
    expected = current if current is not None else {"objective": "max", "n": 50}
    assert stored_fingerprint(runner) == expected


def test_database_without_a_stamp_is_stamped_on_resume(tmp_path):
    runner = make_runner(tmp_path)
    runner._resume_or_start(resuming_run=False)
    add_generation(runner.db, 0, 1)
    runner.evo_config = EvolutionConfig(run_fingerprint={"n": 50})
    assert runner._resume_or_start(resuming_run=True) is True
    assert stored_fingerprint(runner) == {"n": 50}


def test_database_without_a_stamp_is_stamped_on_resume_even_without_a_fingerprint(tmp_path):
    """Every database of the runner has the stamp (`tuna_status` relies on it)."""
    runner = make_runner(tmp_path)
    add_generation(runner.db, 0, 1)
    assert runner.db.get_metadata_value(FINGERPRINT_METADATA_KEY) is None
    runner.db.cursor.execute("SELECT count(*) FROM metadata_store WHERE key = ?", (FINGERPRINT_METADATA_KEY,))
    assert runner.db.cursor.fetchone()[0] == 0
    assert runner._resume_or_start(resuming_run=True) is True
    runner.db.cursor.execute("SELECT count(*) FROM metadata_store WHERE key = ?", (FINGERPRINT_METADATA_KEY,))
    assert runner.db.cursor.fetchone()[0] == 1 and stored_fingerprint(runner) is None


def test_empty_database_is_restamped(tmp_path):
    """A database without programs is a new run: its stamp is not checked."""
    runner = make_runner(tmp_path, run_fingerprint={"n": 50})
    runner._resume_or_start(resuming_run=False)
    runner.evo_config = EvolutionConfig(run_fingerprint={"n": 51})
    assert runner._resume_or_start(resuming_run=True) is False
    assert stored_fingerprint(runner) == {"n": 51}


# ==============================================================================
#       Circuit breaker and cost cap
# ==============================================================================

def test_circuit_breaker_trips_after_failed_generations(tmp_path):
    runner = make_runner(tmp_path, num_branches_per_generation=2, max_failed_generations=3)
    runner._resume_or_start(resuming_run=False)
    add_generation(runner.db, 0, 1, correct=True)
    for generation in [1, 2]:
        add_generation(runner.db, generation, 2, correct=False)
    runner._update_completed_generations()
    runner._check_stop_conditions()
    assert runner.stop_reason is None

    add_generation(runner.db, 3, 2, correct=False)
    runner._update_completed_generations()
    runner.next_generation_to_submit = runner.completed_generations
    runner._check_stop_conditions()
    assert runner.stop_reason == "circuit_breaker"
    record = json.loads((tmp_path / BREAKER_STOP_FILE).read_text())
    assert record["reason"] == "circuit_breaker"
    assert record["failed_generations_streak"] == 3


def test_circuit_breaker_only_counts_this_process_generations(tmp_path):
    """A restart is when the key, model or harness gets fixed: the failed
    generations of earlier processes don't count."""
    runner = make_runner(tmp_path, num_branches_per_generation=2, max_failed_generations=2)
    add_generation(runner.db, 0, 1, correct=True)
    for generation in [1, 2, 3]:
        add_generation(runner.db, generation, 2, correct=False)
    runner._resume_or_start(resuming_run=True)
    runner._check_stop_conditions()
    assert runner.stop_reason is None


def test_exhausted_budget_starts_no_generation(tmp_path, monkeypatch):
    runner = make_runner(tmp_path, max_api_cost=1.0)
    add_generation(runner.db, 0, 1, metadata={"api_costs": 1.5})
    runner._resume_or_start(resuming_run=True)
    runner._save_meta_memory = lambda: None

    async def no_submission():
        raise AssertionError("no generation may start once the budget is spent")

    runner._submit_new_generation = no_submission
    asyncio.run(runner.run(num_steps=5))
    assert runner.stop_reason == "api_budget"
    record = json.loads((tmp_path / BUDGET_STOP_FILE).read_text())
    assert record["reason"] == "api_budget"
    assert record["cost"]["spent"] == 1.5
    assert record["generations_in_flight_finished"] is True


def run_with_fake_jobs(runner, monkeypatch, cost=1.0, correct=True, ticks=3):
    """Replaces the submission, completion and processing of jobs: each
    generation has a single program that costs `cost`, charged when it is
    processed `ticks` loop iterations after it was submitted. Returns the
    total spent at each submission."""
    original_sleep = asyncio.sleep

    async def no_wait(seconds):
        await original_sleep(0)

    monkeypatch.setattr(runner_module.asyncio, "sleep", no_wait)
    runner._save_meta_memory = lambda: None
    spent_at_submission = []

    async def submit():
        generation = runner.next_generation_to_submit
        runner.next_generation_to_submit += 1
        spent_at_submission.append(runner.cost_ledger.total)
        runner.running_jobs.append(SimpleNamespace(generation=generation, ticks=ticks))

    def check_completed():
        for job in runner.running_jobs:
            job.ticks -= 1
        done = [job for job in runner.running_jobs if job.ticks <= 0]
        runner.running_jobs = [job for job in runner.running_jobs if job.ticks > 0]
        return done

    def process(job):
        runner.cost_ledger.charge("api", cost)
        runner.db.add(make_program(job.generation, correct=correct, metadata={"api_costs": cost}))

    runner._submit_new_generation = submit
    runner._check_completed_jobs = check_completed
    runner._process_completed_job = process
    return spent_at_submission


def start_after_generation_0(tmp_path, **evo_config):
    runner = make_runner(tmp_path, num_branches_per_generation=1, **evo_config)
    runner._resume_or_start(resuming_run=False)
    add_generation(runner.db, 0, 1)
    runner.completed_generations = runner.next_generation_to_submit = 1
    return runner


def test_generations_in_flight_finish_after_the_budget_is_spent(tmp_path, monkeypatch):
    """Each generation costs 1.0, with up to 3 in flight."""
    runner = start_after_generation_0(tmp_path, max_parallel_jobs=3, max_api_cost=2.5)
    spent_at_submission = run_with_fake_jobs(runner, monkeypatch)

    in_flight_at_stop = []
    original_stop = runner._stop

    def spy_stop(reason, message):
        in_flight_at_stop.append(runner.next_generation_to_submit - runner.completed_generations)
        original_stop(reason, message)

    runner._stop = spy_stop

    asyncio.run(runner.run(num_steps=9))

    assert runner.stop_reason == "api_budget"
    # no generation started once the cap was reached
    assert all(spent < 2.5 for spent in spent_at_submission)
    # generations were in flight when the run stopped, and they all finished
    assert in_flight_at_stop and in_flight_at_stop[0] > 0
    assert runner.completed_generations == runner.next_generation_to_submit
    assert not runner.running_jobs
    assert runner.cost_ledger.total == len(spent_at_submission) > 2.5
    assert json.loads((tmp_path / BUDGET_STOP_FILE).read_text())["generations_in_flight_finished"] is True

    # a stopped run starts nothing more
    asyncio.run(runner.run(num_steps=9))
    assert len(spent_at_submission) == runner.completed_generations - 1


def test_budget_spent_by_the_last_generations_of_a_period_stops_the_run(tmp_path, monkeypatch):
    """The cap is crossed by the last generation of a `run(num_steps)` call:
    the run stops before the launcher trains, not at the next period."""
    runner = start_after_generation_0(tmp_path, max_parallel_jobs=2, max_api_cost=1.5)
    spent_at_submission = run_with_fake_jobs(runner, monkeypatch)

    asyncio.run(runner.run(num_steps=2))

    assert spent_at_submission == [0.0, 0.0]
    assert runner.completed_generations == 3
    assert runner.stop_reason == "api_budget"
    record = json.loads((tmp_path / BUDGET_STOP_FILE).read_text())
    assert record["cost"]["spent"] == 2.0
    assert record["completed_generations"] == 3
    assert record["generations_in_flight_finished"] is True

    asyncio.run(runner.run(num_steps=2))
    assert len(spent_at_submission) == 2


def test_failed_last_generations_of_a_period_trip_the_breaker(tmp_path, monkeypatch):
    runner = start_after_generation_0(tmp_path, max_parallel_jobs=2, max_failed_generations=2)
    spent_at_submission = run_with_fake_jobs(runner, monkeypatch, cost=0.0, correct=False)

    asyncio.run(runner.run(num_steps=2))

    assert runner.completed_generations == 3
    assert runner.stop_reason == "circuit_breaker"
    record = json.loads((tmp_path / BREAKER_STOP_FILE).read_text())
    assert record["failed_generations_streak"] == 2
    assert record["generations_in_flight_finished"] is True

    asyncio.run(runner.run(num_steps=2))
    assert len(spent_at_submission) == 2


def test_run_ending_at_its_last_generation_is_not_stopped(tmp_path, monkeypatch):
    """A run whose last generation crosses the cap has finished: it gets its
    final summary, not a stop record."""
    runner = start_after_generation_0(tmp_path, num_generations=3, max_parallel_jobs=2, max_api_cost=1.5)
    run_with_fake_jobs(runner, monkeypatch)
    summaries = []
    runner.meta_summarizer = SimpleNamespace(perform_final_summary=lambda *args: summaries.append(args))

    asyncio.run(runner.run(num_steps=5))

    assert runner.completed_generations == 3
    assert runner.stop_reason is None
    assert summaries
    assert not (tmp_path / BUDGET_STOP_FILE).exists()
