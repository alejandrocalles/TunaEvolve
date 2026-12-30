import logging

import pytest
from omegaconf import OmegaConf

from shinka.core.task_hooks import (
    build_task_sys_msg,
    make_post_evaluation_hook,
    run_post_evaluation_hook,
    validate_launch,
)
from shinka.database import Program

CALLS = []


def record_call(**kwargs):
    CALLS.append(kwargs)


def refuse(reason: str):
    raise ValueError(reason)


def build_message(n: int) -> str:
    return f"Find a code of length {n}."


def build_nothing() -> str:
    return ""


def mutate_and_record(*, program: Program, results_dir, label: str):
    program.combined_score = -1.0
    program.public_metrics["changed"] = True
    CALLS.append({"program": program, "results_dir": results_dir, "label": label})


def fail(*, program: Program, results_dir):
    raise RuntimeError("broken hook")


@pytest.fixture(autouse=True)
def clear_calls():
    CALLS.clear()


def config(**task) -> OmegaConf:
    return OmegaConf.create({"evo_config": {"task_sys_msg": None}, **task})


def target(name: str) -> str:
    return f"{__name__}.{name}"


def test_no_hooks_do_nothing():
    cfg = config()
    validate_launch(cfg)
    assert build_task_sys_msg(cfg) is None
    assert make_post_evaluation_hook(cfg) is None


def test_launch_validation_hook_is_called_with_its_arguments():
    validate_launch(config(launch_validation_hook={"_target_": target("record_call"), "n": 50}))
    assert CALLS == [{"n": 50}]


def test_launch_validation_hook_refuses_the_launch_by_raising():
    with pytest.raises(ValueError, match="too slow"):
        validate_launch(config(launch_validation_hook={"_target_": target("refuse"), "reason": "too slow"}))


def test_task_msg_builder_builds_the_system_message():
    cfg = config(task_msg_builder={"_target_": target("build_message"), "n": 50})
    assert build_task_sys_msg(cfg) == "Find a code of length 50."


def test_task_msg_builder_and_task_sys_msg_are_exclusive():
    cfg = config(task_msg_builder={"_target_": target("build_message"), "n": 50})
    cfg.evo_config.task_sys_msg = "A hand-written message."
    with pytest.raises(ValueError, match="both"):
        build_task_sys_msg(cfg)


def test_task_msg_builder_must_return_a_message():
    with pytest.raises(ValueError, match="non-empty string"):
        build_task_sys_msg(config(task_msg_builder={"_target_": target("build_nothing")}))


def test_post_evaluation_hook_gets_a_copy_of_the_program(tmp_path):
    hook = make_post_evaluation_hook(config(post_evaluation_hook={"_target_": target("mutate_and_record"), "label": "x"}))
    program = Program(id="p", code="", correct=True, combined_score=2.0, public_metrics={"d": 3})
    run_post_evaluation_hook(hook, program, str(tmp_path))
    [call] = CALLS
    assert call["label"] == "x" and call["results_dir"] == tmp_path
    assert call["program"].id == "p" and call["program"] is not program
    assert program.combined_score == 2.0 and program.public_metrics == {"d": 3}


def test_post_evaluation_hook_errors_are_logged_not_raised(tmp_path, caplog):
    hook = make_post_evaluation_hook(config(post_evaluation_hook={"_target_": target("fail")}))
    with caplog.at_level(logging.WARNING):
        run_post_evaluation_hook(hook, Program(id="p", code=""), tmp_path)
    assert "post-evaluation hook failed on program p" in caplog.text


@pytest.mark.parametrize("runner_class_name", ["EvolutionRunner", "TunaEvolutionRunner"])
def test_runners_call_the_post_evaluation_hook_after_storing_a_program(tmp_path, runner_class_name):
    import time
    from unittest.mock import MagicMock

    from shinka.core import runner as runner_module

    runner = object.__new__(getattr(runner_module, runner_class_name))
    stored = []
    runner.evo_config = runner_module.EvolutionConfig()
    runner.verbose = False
    runner.logger = MagicMock()
    runner.scheduler = MagicMock(time_limit_seconds=None, get_job_results=MagicMock(return_value=None))
    runner.db = MagicMock(add=lambda program, verbose: stored.append(program))
    runner.meta_summarizer = MagicMock(should_update_meta=MagicMock(return_value=False))
    runner.llm_selection = None
    runner._update_best_solution = lambda: None
    runner._save_meta_memory = lambda: None
    runner.post_evaluation_hook = lambda *, program, results_dir: CALLS.append((program, results_dir))
    program_path = tmp_path / "main.py"
    program_path.write_text("print('hello')")
    job = runner_module.RunningJob(
        job_id="job", exec_fname=str(program_path), results_dir=str(tmp_path / "results"), start_time=time.time(),
        generation=1, parent_id=None, archive_insp_ids=[], top_k_insp_ids=[], code_diff=None, meta_patch_data={},
    )

    runner._process_completed_job(job)

    [(program, results_dir)] = CALLS
    assert program.code == "print('hello')" and program.id == stored[0].id and program is not stored[0]
    assert results_dir == tmp_path / "results"


def test_shinka_launch_runs_the_task_hooks(monkeypatch):
    from pathlib import Path
    from unittest.mock import MagicMock

    from hydra import compose, initialize_config_dir

    from shinka import launch_hydra

    runner_class = MagicMock()
    monkeypatch.setattr(launch_hydra, "EvolutionRunner", runner_class)
    with initialize_config_dir(config_dir=str(Path(__file__).resolve().parents[1] / "configs"), version_base=None):
        cfg = compose(config_name="config", overrides=["variant@_global_=linear_codes_tk_example"])
    launch_hydra.main(cfg)

    kwargs = runner_class.call_args.kwargs
    assert "binary linear [50, 12] code" in kwargs["evo_config"].task_sys_msg
    assert kwargs["post_evaluation_hook"] is not None
    runner_class.return_value.run.assert_called_once()
