#!/usr/bin/env python3
from pathlib import Path
from dotenv import load_dotenv
import hydra
from omegaconf import DictConfig, OmegaConf
from shinka.core import EvolutionRunner
from shinka.core.task_hooks import build_task_sys_msg, make_post_evaluation_hook, validate_launch


@hydra.main(config_path="../configs", config_name="config", version_base=None)
def main(cfg: DictConfig):
    env_path = Path.cwd() / ".env"
    if env_path.exists():
        load_dotenv(dotenv_path=env_path)

    validate_launch(cfg)
    task_sys_msg = build_task_sys_msg(cfg)

    print("Experiment configurations:")
    print(OmegaConf.to_yaml(cfg, resolve=True))

    job_cfg = hydra.utils.instantiate(cfg.job_config)
    db_cfg = hydra.utils.instantiate(cfg.db_config)
    evo_cfg = hydra.utils.instantiate(cfg.evo_config)
    if task_sys_msg is not None:
        # set after resolving the configuration, which would read `${...}` in the message as an interpolation
        evo_cfg.task_sys_msg = task_sys_msg
        print(f"Task system message built by task_msg_builder:\n{task_sys_msg}")

    evo_runner = EvolutionRunner(
        evo_config=evo_cfg,
        job_config=job_cfg,
        db_config=db_cfg,
        verbose=cfg.verbose,
        post_evaluation_hook=make_post_evaluation_hook(cfg),
        run_config=OmegaConf.to_container(cfg, resolve=True),
    )
    evo_runner.run()


if __name__ == "__main__":
    main()
