import asyncio
import types

import pytest

from shinka.train import launcher as launcher_module
from shinka.train.launcher import TunaEvolveLauncher
from shinka.train.configuration import DPOTrainingConfig, EvoTuneConfig
from shinka.vllm import VLLMConfig


class FakeRunner:
    def __init__(self, llm_models, meta_llm_models=None, novelty_llm_models=None, num_generations=3):
        self.evo_config = types.SimpleNamespace(
            llm_models=llm_models,
            meta_llm_models=meta_llm_models,
            novelty_llm_models=novelty_llm_models,
            num_generations=num_generations,
        )
        self.completed_generations = 0
        self.stop_reason = None
        self.started = False
        self.steps = []
        self.model_checkpoint = None
        # the checkpoint that served each call to `run`
        self.served = []

    async def start(self):
        # like the runner, which evaluates generation 0
        self.started = True
        self.completed_generations = 1

    def set_model_checkpoint(self, period, path):
        self.model_checkpoint = (period, path)

    async def run(self, num_steps):
        self.steps.append(num_steps)
        self.served.append(self.model_checkpoint)
        self.completed_generations += num_steps


def make_launcher(tmp_path, runner, training_enabled, model_id="google/gemma-3-4b-it", log_dir=None):
    training_config = DPOTrainingConfig(
        model_id=model_id,
        base_output_dir=str(tmp_path),
        log_dir=None if log_dir is None else str(log_dir),
        evotune=EvoTuneConfig(training_enabled=training_enabled),
    )
    return TunaEvolveLauncher(evolution_runner=runner, training_config=training_config, vllm_config=VLLMConfig())


def test_no_local_model_without_training(tmp_path):
    launcher = make_launcher(tmp_path, FakeRunner(["gemini-3-flash-preview"]), training_enabled=False)
    assert launcher._served_model_id() is None


def test_local_model_without_training_is_served(tmp_path):
    runner = FakeRunner(["gemini-3-flash-preview", "local-qwen/qwen3-4b"])
    # the trained model id is ignored without training
    assert make_launcher(tmp_path, runner, training_enabled=False)._served_model_id() == "qwen/qwen3-4b"


def test_several_local_models_without_training_are_refused(tmp_path):
    runner = FakeRunner(["local-qwen/qwen3-4b"], meta_llm_models=["local-google/gemma-3-4b-it"])
    with pytest.raises(ValueError, match="several local models"):
        make_launcher(tmp_path, runner, training_enabled=False)._served_model_id()


def test_trained_model_must_be_a_local_model(tmp_path):
    runner = FakeRunner(["google/gemma-3-4b-it"])
    with pytest.raises(ValueError, match="not found"):
        make_launcher(tmp_path, runner, training_enabled=True)._served_model_id()


def test_trained_model_is_served(tmp_path):
    runner = FakeRunner(["gemini-3-flash-preview", "local-google/gemma-3-4b-it"])
    assert make_launcher(tmp_path, runner, training_enabled=True)._served_model_id() == "google/gemma-3-4b-it"


def test_other_local_models_with_training_are_refused(tmp_path):
    runner = FakeRunner(["local-google/gemma-3-4b-it"], novelty_llm_models=["local-qwen/qwen3-4b"])
    with pytest.raises(ValueError, match="other than the trained model"):
        make_launcher(tmp_path, runner, training_enabled=True)._served_model_id()


def test_evolution_without_local_model_starts_no_server(tmp_path, monkeypatch):
    def no_server(*args, **kwargs):
        raise AssertionError("a vLLM server was started")

    monkeypatch.setattr(launcher_module, "VLLMServer", no_server)
    runner = FakeRunner(["gemini-3-flash-preview"])
    asyncio.run(make_launcher(tmp_path, runner, training_enabled=False).launch())
    assert runner.started and runner.steps == [3]
    # API models only: no checkpoint to stamp
    assert runner.served == [None]


def test_invalid_models_stop_before_evolution(tmp_path):
    runner = FakeRunner(["local-qwen/qwen3-4b", "local-google/gemma-3-4b-it"])
    asyncio.run(make_launcher(tmp_path, runner, training_enabled=False).launch())
    assert not runner.started


def test_clients_are_pointed_at_the_server(tmp_path, monkeypatch):
    servers = []

    class FakeServer:
        def __init__(self, model_path_or_id, served_model_name, config, log_subdir=None):
            self.model_path_or_id, self.log_subdir = model_path_or_id, log_subdir
            self.base_url, self.api_key = "http://127.0.0.1:9123/v1", "key"
            servers.append(self)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    addresses = []
    monkeypatch.setattr(launcher_module, "VLLMServer", FakeServer)
    monkeypatch.setattr(launcher_module, "set_local_vllm_server", lambda url, key: addresses.append((url, key)))
    runner = FakeRunner(["local-qwen/qwen3-4b"])
    asyncio.run(make_launcher(tmp_path, runner, training_enabled=False).launch())
    assert [s.model_path_or_id for s in servers] == ["qwen/qwen3-4b"]
    assert servers[0].log_subdir is None
    assert addresses == [("http://127.0.0.1:9123/v1", "key")]
    # the base model's weights: period 0, as in a run with training
    assert runner.served == [(0, "qwen/qwen3-4b")]


def test_period_names_are_used_for_checkpoints_and_logs(tmp_path):
    runner = FakeRunner(["local-google/gemma-3-4b-it"], num_generations=25)
    launcher = make_launcher(tmp_path, runner, training_enabled=True)
    launcher.training_config.evotune.num_generations_per_period = 2
    assert launcher._period_name(3) == "period_03"
    assert launcher._base_checkpoints_path(3).name == "checkpoints_for_period_03"


def test_training_periods_train_the_served_model_and_record_timings(tmp_path, monkeypatch):
    import json

    from shinka.train.distributed import BatchPlan, TrainingPlan, TrainingReport

    class FakeServer:
        def __init__(self, model_path_or_id, served_model_name, config, log_subdir=None):
            self.model_path_or_id = model_path_or_id
            self.base_url, self.api_key = "http://127.0.0.1:9123/v1", None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    trainings = []

    def fake_training(dataset, model_dir, checkpoints_dir, save_dir, training_config, log_dir):
        assert log_dir is None
        trainings.append((model_dir, checkpoints_dir, save_dir))
        plan = TrainingPlan(strategy="ddp", num_processes=2, batch=BatchPlan(2, 1, 4), reason="test")
        pairs = {"pairs": 3, "pairs_trained": 2, "pairs_dropped": 1}
        return plan, TrainingReport(timings={"train_s": 2.0}, pairs=pairs)

    monkeypatch.setattr(launcher_module, "VLLMServer", FakeServer)
    monkeypatch.setattr(launcher_module, "set_local_vllm_server", lambda url, key: None)
    monkeypatch.setattr(launcher_module, "build_dpo_dataset", lambda programs, **filters: ["pair"] * 3)
    monkeypatch.setattr(launcher_module, "run_dpo_training", fake_training)
    monkeypatch.setattr(TunaEvolveLauncher, "_copy_base_model", staticmethod(lambda model_id, destination: None))

    # generation 0, then 3 evolution periods of 2 generations with 2 training periods between them
    runner = FakeRunner(["local-google/gemma-3-4b-it"], num_generations=7)
    runner.db = types.SimpleNamespace(get_all_programs=lambda: [])
    launcher = make_launcher(tmp_path, runner, training_enabled=True)
    launcher.training_config.evotune.num_generations_per_period = 2
    # left by a previous run whose checkpoint folders were removed
    (tmp_path / launcher_module.PERIOD_TIMINGS_FILE).write_text('{"period": 7}\n')
    asyncio.run(launcher.launch())

    assert runner.steps == [2, 2, 2]
    # each evolution period is stamped with the weights it serves
    assert runner.served == [(period, launcher._save_dir(period)) for period in range(3)]
    assert trainings == [
        (launcher._save_dir(0), launcher._base_checkpoints_dir(1), launcher._save_dir(1)),
        (launcher._save_dir(1), launcher._base_checkpoints_dir(2), launcher._save_dir(2)),
    ]
    lines = [json.loads(line) for line in (tmp_path / launcher_module.PERIOD_TIMINGS_FILE).read_text().splitlines()]
    assert [line["period"] for line in lines] == [0, 1, 2]
    assert lines[0]["training_strategy"] == "ddp" and lines[0]["training_processes"] == 2
    assert lines[0]["preference_pairs"] == 3
    assert lines[0]["training_phases_s"] == {"train_s": 2.0}
    assert lines[0]["training_pairs"] == {"pairs": 3, "pairs_trained": 2, "pairs_dropped": 1}
    assert {"vllm_startup_s", "evolution_s", "dataset_s", "training_s"} <= set(lines[0])
    # the last evolution period isn't followed by training
    assert "training_s" not in lines[2]


def test_stopped_run_ends_the_training_periods(tmp_path, monkeypatch):
    """A run stopped by a safeguard (cost cap, circuit breaker) neither trains
    nor starts another evolution period."""

    class FakeServer:
        def __init__(self, model_path_or_id, served_model_name, config, log_subdir=None):
            self.base_url, self.api_key = "http://127.0.0.1:9123/v1", None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    class StoppingRunner(FakeRunner):
        async def run(self, num_steps):
            await super().run(num_steps)
            self.stop_reason = "api_budget"

    def no_training(*args, **kwargs):
        raise AssertionError("a stopped run must not train")

    monkeypatch.setattr(launcher_module, "VLLMServer", FakeServer)
    monkeypatch.setattr(launcher_module, "set_local_vllm_server", lambda url, key: None)
    monkeypatch.setattr(launcher_module, "build_dpo_dataset", no_training)
    monkeypatch.setattr(launcher_module, "run_dpo_training", no_training)
    monkeypatch.setattr(TunaEvolveLauncher, "_copy_base_model", staticmethod(lambda model_id, destination: None))

    runner = StoppingRunner(["local-google/gemma-3-4b-it"], num_generations=7)
    launcher = make_launcher(tmp_path, runner, training_enabled=True)
    launcher.training_config.evotune.num_generations_per_period = 2
    asyncio.run(launcher.launch())

    assert runner.steps == [2]


def test_training_records_go_to_the_log_dir(tmp_path, monkeypatch):
    import json

    from shinka.train.distributed import BatchPlan, TrainingPlan, TrainingReport

    class FakeServer:
        def __init__(self, model_path_or_id, served_model_name, config, log_subdir=None):
            self.base_url, self.api_key = "http://127.0.0.1:9123/v1", None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    log_dirs = []

    def fake_training(dataset, model_dir, checkpoints_dir, save_dir, training_config, log_dir):
        log_dirs.append(log_dir)
        return TrainingPlan(strategy="none", num_processes=1, batch=BatchPlan(4, 2, 8), reason="test"), TrainingReport()

    monkeypatch.setattr(launcher_module, "VLLMServer", FakeServer)
    monkeypatch.setattr(launcher_module, "set_local_vllm_server", lambda url, key: None)
    monkeypatch.setattr(launcher_module, "build_dpo_dataset", lambda programs, **filters: ["pair"])
    monkeypatch.setattr(launcher_module, "run_dpo_training", fake_training)
    monkeypatch.setattr(TunaEvolveLauncher, "_copy_base_model", staticmethod(lambda model_id, destination: None))

    checkpoints, logs = tmp_path / "scratch" / "checkpoints", tmp_path / "outputs" / "training_logs"
    runner = FakeRunner(["local-google/gemma-3-4b-it"], num_generations=5)
    runner.db = types.SimpleNamespace(get_all_programs=lambda: [])
    launcher = make_launcher(checkpoints, runner, training_enabled=True, log_dir=logs)
    launcher.training_config.evotune.num_generations_per_period = 2
    asyncio.run(launcher.launch())

    # named like the checkpoints of the model each training produces
    assert log_dirs == [str(logs / "period_1")]
    assert launcher._base_checkpoints_path(1).name == "checkpoints_for_period_1"
    lines = (logs / launcher_module.PERIOD_TIMINGS_FILE).read_text().splitlines()
    assert [json.loads(line)["period"] for line in lines] == [0, 1]
    assert not (checkpoints / launcher_module.PERIOD_TIMINGS_FILE).exists()


def test_existing_training_logs_are_not_overwritten(tmp_path):
    from shinka.train.distributed import PREFERENCE_PAIRS_FILE

    logs = tmp_path / "training_logs"
    runner = FakeRunner(["local-google/gemma-3-4b-it"])
    launcher = make_launcher(tmp_path / "checkpoints", runner, training_enabled=True, log_dir=logs)
    launcher_module.check_no_previous_training(launcher.training_config)
    # the logs of vLLM may share the folder names: only training records count
    (logs / "period_1").mkdir(parents=True)
    (logs / "period_1" / "vllm.out").write_text("")
    launcher_module.check_no_previous_training(launcher.training_config)
    (logs / "period_1" / PREFERENCE_PAIRS_FILE).write_text("{}")
    with pytest.raises(ValueError, match="logs of 1 training period"):
        launcher_module.check_no_previous_training(launcher.training_config)
    asyncio.run(launcher.launch())
    assert not runner.started


def test_launch_is_checked_from_the_configurations_alone(tmp_path):
    """`main.py` checks a launch before it builds the runner."""
    evo_config = types.SimpleNamespace(
        llm_models=["local-google/gemma-3-4b-it"], meta_llm_models=None, novelty_llm_models=None
    )
    training_config = DPOTrainingConfig(
        model_id="google/gemma-3-4b-it",
        base_output_dir=str(tmp_path),
        evotune=EvoTuneConfig(training_enabled=True),
    )
    assert launcher_module.check_launch(evo_config, training_config) == "google/gemma-3-4b-it"

    (tmp_path / "checkpoints_for_period_0").mkdir()
    with pytest.raises(ValueError, match="existing checkpoint folder"):
        launcher_module.check_launch(evo_config, training_config)
    # without training, the checkpoints of another run don't matter
    training_config.evotune.training_enabled = False
    assert launcher_module.check_launch(evo_config, training_config) == "google/gemma-3-4b-it"

    runner = FakeRunner(["local-google/gemma-3-4b-it"])
    launcher = make_launcher(tmp_path, runner, training_enabled=True)
    asyncio.run(launcher.launch())
    assert not runner.started


def test_dataset_filters_and_untrained_latest_generations(tmp_path, monkeypatch, caplog):
    from shinka.train.distributed import BatchPlan, TrainingPlan, TrainingReport

    class FakeServer:
        def __init__(self, model_path_or_id, served_model_name, config, log_subdir=None):
            self.base_url, self.api_key = "http://127.0.0.1:9123/v1", None

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    filters = []

    def fake_dataset(programs, **kwargs):
        filters.append(kwargs)
        return ["pair"]

    def fake_training(dataset, model_dir, checkpoints_dir, save_dir, training_config, log_dir):
        # the pairs of generations 3-4 (the last evolution period) were too long
        pairs = {"generations": [1, 2, 3, 4], "generations_trained": [1, 2]}
        return TrainingPlan("none", 1, BatchPlan(4, 2, 8), "test"), TrainingReport(pairs=pairs)

    monkeypatch.setattr(launcher_module, "VLLMServer", FakeServer)
    monkeypatch.setattr(launcher_module, "set_local_vllm_server", lambda url, key: None)
    monkeypatch.setattr(launcher_module, "build_dpo_dataset", fake_dataset)
    monkeypatch.setattr(launcher_module, "run_dpo_training", fake_training)
    monkeypatch.setattr(TunaEvolveLauncher, "_copy_base_model", staticmethod(lambda model_id, destination: None))

    # evolution periods of generations 1-2, 3-4 and 5-6, with trainings after the first two
    runner = FakeRunner(["local-google/gemma-3-4b-it"], num_generations=7)
    runner.db = types.SimpleNamespace(get_all_programs=lambda: [])
    launcher = make_launcher(tmp_path, runner, training_enabled=True)
    launcher.training_config.evotune.num_generations_per_period = 2
    launcher.training_config.evotune.dataset_window = 4
    launcher.training_config.evotune.percentile_threshold_for_chosen_program = 0.5
    asyncio.run(launcher.launch())

    assert filters == [{"dataset_window": 4, "percentile_threshold_for_chosen_program": 0.5}] * 2
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING" and "trains on no" in r.getMessage()]
    # the first training has pairs of generations 1-2; the second has none of generations 3-4
    assert len(warnings) == 1
    assert "Training period 2" in warnings[0] and "generations 3-4" in warnings[0]
    assert "generation(s) [3, 4] are dropped" in warnings[0]
