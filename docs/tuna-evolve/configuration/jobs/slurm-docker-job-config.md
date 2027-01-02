# `SlurmDockerJobConfig`

Evaluations run as Slurm jobs, each in a Docker container. Use it to isolate
evolved programs from the node, or when the evaluator needs a system setup
that conda can't provide. No file in `configs/` uses it.

| | |
|---|---|
| Class | `shinka.launch.SlurmDockerJobConfig` ([`shinka/launch/scheduler.py`](../../../../shinka/launch/scheduler.py)), a [`JobConfig`](./job-config.md) |
| YAML key | `job_config`, with `evo_config.job_type: slurm_docker` |
| Set in | nothing in `configs/`; write it in a cluster or variant file |
| Read by | `JobScheduler`, `shinka/launch/slurm.py` |
| Origin | ShinkaEvolve |

```yaml
job_config:
  _target_: shinka.launch.SlurmDockerJobConfig
  eval_program_path: "examples/my_task/evaluate.py"
  image: "my-registry/my-task:latest"
  docker_flags: "-v /shared/tuna:/workspace -w /workspace"
  partition: "cpu"
  time: "00:10:00"
  cpus: 2
  gpus: 0
  mem: "8G"

evo_config:
  job_type: "slurm_docker"
```

Each evaluation submits an `sbatch` script that loads the image (see
`image_tar_path`), then runs:

```bash
docker run --rm <docker_flags> <image> \
    python /workspace/<eval_program_path> --program_path /workspace/<program> --results_dir <folder>
```

**The container must see the repository at `/workspace`.** The script and the
program are given as paths under `/workspace/`, which only works if
`docker_flags` mounts the folder `main.py` was launched from there. The
results folder is passed as is, so the program's path must be relative,
which it is with the default `results_dir`. The same folder must then be
reachable, at the same place, from inside the container. Mounting the
repository at `/workspace` and working from there (`-w /workspace`) does
both. The nodes must be able to run `docker` in Slurm jobs.

The job's output goes to `job_log.out` and `job_log.err` in the program's
`results/` folder, as with the other Slurm jobs.

Fields of every job configuration: [`eval_program_path`](./job-config.md#eval_program_path),
[`extra_cmd_args`](./job-config.md#extra_cmd_args).

## Container

### `image`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"ubuntu:latest"` | not set |

The Docker image the evaluation runs in. It must provide `python` and the
evaluator's dependencies (with `shinka/eval_hydra.py`, also `hydra-core`
and `shinka`). The default has no Python, so set it.

### `image_tar_path`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | not set |

A `docker save` archive of the image, loaded in each job with `docker load`.
The job fails if the file doesn't exist. Use it on clusters whose nodes
can't reach a registry; the path must be visible from the nodes.

With `null`, the machine that submits the job pulls the image once and saves
it in `~/docker_cache/`. Each job then loads it from there, or pulls it
again from the registry if it can't.

### `docker_flags`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `""` | not set |

Options of `docker run`, inserted as written, e.g.
`-v /shared/tuna:/workspace -w /workspace --network none`. Mount the
repository at `/workspace` (see above). `--network none` keeps evolved
programs off the network. For GPUs, add `--gpus all` as well as `gpus`.

## Slurm resources

These have the same meaning as in
[`SlurmCondaJobConfig`](./slurm-conda-job-config.md).

### `partition`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"gpu"` | not set |

The Slurm partition (`--partition`).

### `time`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"01:00:00"` | not set |

The job's time limit (`--time`), as `hh:mm:ss` only (see
[slurm-conda-job-config.md](./slurm-conda-job-config.md#time)). Loading the
image counts toward it.

### `cpus`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | not set |

CPUs per job (`--cpus-per-task`).

### `gpus`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `1` | not set |

GPUs per job (`--gres=gpu:<gpus>`). The container only sees them with
`--gpus` in `docker_flags`.

### `mem`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `"8G"` | not set |

Memory per job (`--mem`). `null` leaves it to the partition's default.

## See also

- [job-config.md](./job-config.md): the common fields and how the job type is
  chosen.
- [slurm-conda-job-config.md](./slurm-conda-job-config.md): Slurm jobs
  without a container.
