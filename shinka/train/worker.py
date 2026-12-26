"""A DPO training process, one of those `torchrun` launches for a training
period with DDP or FSDP (see `shinka.train.distributed`).

Usage (normally run by `run_dpo_training`):
    python -m torch.distributed.run --standalone --nproc-per-node=<N> -m shinka.train.worker <spec.json>
"""
import argparse
import json
import logging
import os
import pathlib
import sys
from typing import List, Optional

from torch.distributed.elastic.multiprocessing.errors import record


# `record` writes the traceback of an exception to the error file `torchrun`
# reads, so that its summary of the failure shows the cause (otherwise it only
# says "To enable traceback see ...")
@record
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("spec", type=pathlib.Path, help="The specification of the training period (JSON)")
    args = parser.parse_args(argv)

    rank = int(os.environ.get("RANK", "0"))
    logging.basicConfig(
        # the other processes only report problems, the main process reports progress
        level=logging.INFO if rank == 0 else logging.WARNING,
        format=f"%(asctime)s - [rank {rank}] %(name)s - %(levelname)s - %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
        force=True,
    )
    if rank != 0:
        # one progress bar is enough
        os.environ.setdefault("TQDM_DISABLE", "1")

    # imported after the logging setup and the environment variables above
    from .distributed import WorkerSpec
    from .dpo import train_dpo_distributed

    spec = WorkerSpec.load(args.spec)
    timings = train_dpo_distributed(
        dataset_dir=spec.dataset_dir,
        model_dir=spec.model_dir,
        checkpoints_dir=spec.checkpoints_dir,
        save_dir=spec.save_dir,
        hyperparameters=spec.hyperparameters,
        hardware_config=spec.hardware,
        lora_config=spec.lora,
        logging_steps=spec.logging_steps,
        strategy=spec.strategy,
        per_device_batch_size=spec.per_device_batch_size,
        gradient_accumulation_steps=spec.gradient_accumulation_steps,
        fsdp_config=spec.fsdp_config,
        save_epoch_checkpoints=spec.save_epoch_checkpoints,
        use_cpu=spec.use_cpu,
        log_dir=spec.log_dir,
    )
    if timings is not None and spec.timings_path is not None:
        pathlib.Path(spec.timings_path).write_text(json.dumps(timings, indent=2))


if __name__ == "__main__":
    main()
