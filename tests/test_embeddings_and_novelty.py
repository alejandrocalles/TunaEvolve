"""Tests of the embedding configuration and of the novelty check: which
setting names the embedding model, that no embedding client (and no API key)
is needed without one, and that each candidate's novelty is checked once."""
import asyncio
import logging
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

import shinka.core.runner as runner_module
from shinka.core.novelty_judge import AsyncNoveltyJudge, NoveltyJudge
from shinka.core.run_safety import CostLedger
from shinka.core.runner import (
    EvolutionConfig,
    PatchJob,
    ReadableSemaphore,
    TunaEvolutionRunner,
)
from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.launch import LocalJobConfig
from shinka.llm import AsyncClientConfig
from shinka.llm.models.result import QueryResult

CODE = "def f():\n    return 1\n"
API_KEYS = ("OPENAI_API_KEY", "AZURE_OPENAI_API_KEY", "GEMINI_API_KEY")


@pytest.fixture(autouse=True)
def quiet_logs():
    logging.disable(logging.INFO)
    yield
    logging.disable(logging.NOTSET)


@pytest.fixture
def no_api_keys(monkeypatch):
    for name in API_KEYS:
        monkeypatch.delenv(name, raising=False)


class FakeEmbeddingClient:
    """Records the model the runner asks for, without any API."""

    def __init__(self, model_name, verbose=False):
        self.model_name = model_name

    def get_embedding(self, code):
        return [1.0, 0.0], 0.0


def build_runner(tmp_path, embedding_model=None):
    """A real `TunaEvolutionRunner`, with a local model that is never queried."""
    (tmp_path / "initial.py").write_text(CODE)
    evo_config = EvolutionConfig(
        results_dir=str(tmp_path / "results"),
        init_program_path=str(tmp_path / "initial.py"),
        llm_models=["local-test/model"],
        embedding_model=embedding_model,
        async_llm_client_config=AsyncClientConfig(
            max_parallel_queries=[1], min_seconds_between_api_requests=[0.1]
        ),
    )
    db_config = DatabaseConfig(db_path="evolution_db.sqlite")
    job_config = LocalJobConfig(eval_program_path=str(tmp_path / "initial.py"))
    return TunaEvolutionRunner(
        evo_config=evo_config, job_config=job_config, db_config=db_config, verbose=False
    )


# ==============================================================================
#       evo_config.embedding_model is the only source of truth
# ==============================================================================

def test_evo_config_embedding_model_is_the_one_used(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_module, "EmbeddingClient", FakeEmbeddingClient)
    runner = build_runner(tmp_path, embedding_model="gemini-embedding-001")
    assert runner.embedding.model_name == "gemini-embedding-001"


def test_database_config_has_no_embedding_model():
    """The database embeds nothing: a model set there would be ignored, so
    it is refused."""
    with pytest.raises(TypeError, match="embedding_model"):
        DatabaseConfig(embedding_model="gemini-embedding-001")


# ==============================================================================
#       No embedding model: no embedding client, no API key
# ==============================================================================

def test_runner_without_embedding_model_needs_no_api_key(tmp_path, no_api_keys, monkeypatch):
    def refuse(**kwargs):
        raise AssertionError("no embedding client should be created")

    monkeypatch.setattr(runner_module, "EmbeddingClient", refuse)
    runner = build_runner(tmp_path, embedding_model=None)
    assert runner.embedding is None

    exec_file = tmp_path / "main.py"
    exec_file.write_text(CODE)
    assert runner.get_code_embedding(str(exec_file)) == ([], 0.0)


# `add` already clusters into 4 once there are 4 programs, too few for GMM
@pytest.mark.filterwarnings("ignore:Number of distinct clusters")
def test_database_clusters_stored_embeddings_without_api_key(no_api_keys):
    """The database reduces and clusters embeddings (for the web UI) without
    an embedding client, so it needs no key either."""
    db = ProgramDatabase(DatabaseConfig(db_path=None, migration_interval=10**6))
    embeddings = np.random.default_rng(0).normal(size=(8, 5))
    for index, embedding in enumerate(embeddings):
        db.add(Program(id=str(uuid.uuid4()), code=CODE, generation=index, correct=True,
                       combined_score=float(index), embedding=embedding.tolist()))

    db._recompute_embeddings_and_clusters(num_clusters=2)

    programs = db.get_all_programs()
    assert all(len(p.embedding_pca_2d) == 2 and len(p.embedding_pca_3d) == 3 for p in programs)
    assert {p.embedding_cluster_id for p in programs} <= {0, 1}


# ==============================================================================
#       Each candidate's novelty is checked once
# ==============================================================================

class FakeNoveltyLLM:
    """Judges every candidate a copy, each judgment costing `cost`."""

    def __init__(self, cost=0.5):
        self.cost = cost
        self.num_queries = 0

    def get_kwargs(self):
        return {}

    def _result(self, msg, system_msg):
        self.num_queries += 1
        return QueryResult("NOT NOVEL: a copy", msg, system_msg, [], "fake", {}, 0, 0, cost=self.cost)


class SyncFakeNoveltyLLM(FakeNoveltyLLM):
    def query(self, msg, system_msg, llm_kwargs):
        return self._result(msg, system_msg)


class AsyncFakeNoveltyLLM(FakeNoveltyLLM):
    async def query(self, msg, system_msg, llm_kwargs):
        return self._result(msg, system_msg)


class FakeDatabase:
    """Every candidate is a near-copy of a program of the island."""

    def __init__(self):
        self.num_similarity_queries = 0
        self.island_manager = SimpleNamespace(are_all_islands_initialized=lambda: True)

    def compute_similarity(self, code_embedding, island_idx):
        self.num_similarity_queries += 1
        return [0.99, 0.2]

    def get_most_similar_program(self, code_embedding, island_idx):
        return Program(id="existing", code=CODE)


def test_judge_assesses_a_candidate_once(tmp_path):
    exec_file = tmp_path / "main.py"
    exec_file.write_text(CODE)
    llm, db = SyncFakeNoveltyLLM(), FakeDatabase()
    judge = NoveltyJudge(novelty_llm_client=llm, similarity_threshold=0.9)

    accepted, metadata = judge.assess_novelty(
        str(exec_file), [1.0, 0.0], Program(id="parent", code=CODE, island_idx=0), db
    )

    assert accepted is False
    assert llm.num_queries == db.num_similarity_queries == 1
    assert metadata["novelty_checks_performed"] == 1
    assert metadata["novelty_total_cost"] == 0.5


def test_patch_job_checks_each_candidate_once(tmp_path, monkeypatch):
    """With every candidate rejected, a branch makes `max_novelty_attempts`
    candidates and judges each once: 3 judgments, not 3 × 3."""
    max_novelty_attempts = 3
    llm, db = AsyncFakeNoveltyLLM(cost=0.5), FakeDatabase()
    runner = SimpleNamespace(
        evo_config=SimpleNamespace(
            num_generations=2,
            num_branches_per_generation=1,
            max_patch_attempts=1,
            max_novelty_attempts=max_novelty_attempts,
        ),
        llm=SimpleNamespace(get_kwargs=lambda: {"model_name": "fake"}),
        db=db,
        novelty_judge=AsyncNoveltyJudge(novelty_llm_client=llm, similarity_threshold=0.9),
        get_code_embedding=lambda exec_fname: ([1.0, 0.0], 0.0),
        semaphore=ReadableSemaphore(1),
        cost_ledger=CostLedger(),
        results_dir=str(tmp_path),
        lang_ext="py",
    )
    job = PatchJob(
        runner=runner,
        current_gen=1,
        branch_id=0,
        parent_program=Program(id="parent", code=CODE, island_idx=0),
        archive_programs=[],
        top_k_programs=[],
        system_msg="system",
        user_msg="user",
        patch_type="diff",
        meta_recommendations=(None, None, None),
    )
    candidates = []

    async def generate_patch(novelty_attempt_index):
        candidates.append(novelty_attempt_index)
        job._exec_filepath().write_text(CODE)

    monkeypatch.setattr(job, "_generate_patch", generate_patch)
    monkeypatch.setattr(job, "_submit_as_running_job", lambda: None)

    asyncio.run(job.run())

    assert candidates == list(range(max_novelty_attempts))
    assert llm.num_queries == db.num_similarity_queries == max_novelty_attempts
    # every judgment is counted and charged, not only the last candidate's
    assert job.meta_patch_data["novelty_checks_performed"] == max_novelty_attempts
    assert job.meta_patch_data["novelty_cost"] == 0.5 * max_novelty_attempts
    assert runner.cost_ledger.spent_by_kind["novelty"] == 0.5 * max_novelty_attempts
