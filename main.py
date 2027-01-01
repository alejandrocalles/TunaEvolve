#!/usr/bin/env python3
import os
import sys
from pathlib import Path
from dotenv import load_dotenv
import hydra
from omegaconf import DictConfig, OmegaConf
from shinka.core import TunaEvolutionRunner
import asyncio
from shinka.utils.cuda_env import diagnose
from shinka.llm.client import local_vllm_model_ids
from shinka.core.task_hooks import build_task_sys_msg, make_post_evaluation_hook, validate_launch


def uses_gpu(cfg: DictConfig) -> bool:
    """Whether the run trains the model or serves one with vLLM.

    Reads the configuration without instantiating it: the training
    configuration imports PyTorch, which fails on a broken CUDA setup.
    """
    if cfg.training_config.evotune.training_enabled:
        return True
    evo_cfg = cfg.evo_config
    model_names = [
        *(evo_cfg.get("llm_models") or []),
        *(evo_cfg.get("meta_llm_models") or []),
        *(evo_cfg.get("novelty_llm_models") or []),
    ]
    return bool(local_vllm_model_ids(model_names))


@hydra.main(config_path="./configs", config_name="tuna_config", version_base=None)
def main(cfg: DictConfig):
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)

    validate_launch(cfg)
    task_sys_msg = build_task_sys_msg(cfg)

    if not uses_gpu(cfg):
        print("Training is disabled and no local model is used: skipping the CUDA environment check.")
    elif os.environ.get("TUNA_SKIP_CUDA_CHECK") != "1":
        report = diagnose()
        if report.errors:
            sys.exit(f"{report.format()}\n\nTo skip this check, set TUNA_SKIP_CUDA_CHECK=1.")
        if report.warnings:
            print(report.format())

    # Imported after the check: it imports PyTorch, which fails on a broken CUDA setup
    from shinka.train import TunaEvolveLauncher
    from shinka.train.launcher import check_launch

    print("Experiment configurations:")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    job_cfg = hydra.utils.instantiate(cfg.job_config)
    db_cfg = hydra.utils.instantiate(cfg.db_config)
    evo_cfg = hydra.utils.instantiate(cfg.evo_config)
    training_cfg = hydra.utils.instantiate(cfg.training_config)
    vllm_cfg = hydra.utils.instantiate(cfg.vllm_config)
    if task_sys_msg is not None:
        # set after resolving the configuration, which would read `${...}` in the message as an interpolation
        evo_cfg.task_sys_msg = task_sys_msg
        print(f"Task system message built by task_msg_builder:\n{task_sys_msg}")

    # Before the runner is built, which adds the database and the launch record to the
    # run's folder (Hydra has already created it, with `.hydra/`)
    try:
        check_launch(evo_cfg, training_cfg)
    except ValueError as error:
        sys.exit(f"{error}. Exiting...")

    evo_runner = TunaEvolutionRunner(
        evo_config=evo_cfg,
        job_config=job_cfg,
        db_config=db_cfg,
        verbose=cfg.verbose,
        post_evaluation_hook=make_post_evaluation_hook(cfg),
        run_config=OmegaConf.to_container(cfg, resolve=True),
    )

    launcher = TunaEvolveLauncher(
        evolution_runner=evo_runner,
        training_config=training_cfg,
        vllm_config=vllm_cfg,
        verbose=cfg.verbose,
    )

    asyncio.run(launcher.launch())


if __name__ == "__main__":
    main()

