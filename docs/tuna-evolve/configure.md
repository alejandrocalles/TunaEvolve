# Configuring a TunaEvolve run (guide for Claude)

This file is written for Claude. When a user asks to be walked through it,
interview them and produce a working configuration for a TunaEvolve run.
For the meaning of each option, see the
[configuration reference](./configuration/README.md); for the shipped files
and how variants work, [config-files.md](./configuration/config-files.md).
Read the reference page of a setting before explaining it to the user.

## How to run the interview

- **Scope.** Only local runs on a single machine (one or more GPUs). The
  evaluation jobs always run locally (`cluster@_global_: local`). Don't ask
  about Slurm, conda environments or GCP unless the user brings them up.
- **One topic at a time.** Say where you are ("Step 3 of 6: models").
- **Recommend, then ask.** Each question comes with a suggested answer and one
  line of why, so the user can just say yes.
- **Look facts up instead of asking.** Don't ask what can be found with a
  command or by reading the repository.
- **Explain jargon once**, in one plain sentence, the first time it comes up
  (generation, island, patch, DPO, LoRA, ...).
- **Don't ask about options with sensible defaults.** Offer the advanced
  settings at the end; don't push them.
- At the start, ask once whether the user wants explanations along the way or
  a quick setup, and adjust.
- Don't estimate how long a run will take or what it will cost: this depends
  on the task. The only estimate allowed is the rough evaluation time from
  timing the initial program (steps 2 and 4). If it matters, ask the user
  what budget they have.
- The user can go back to any step; the variant file holds the state.

**Output:** a new file `configs/variant/<name>.yaml` and a launch command.
Never edit the shared files in `configs/database/`, `configs/evolution/`,
`configs/training/`, `configs/inference/`, `configs/task/` or
`configs/tuna_config.yaml`.

## Step 1: Check the environment

Run these yourself and summarize the result in plain language:

- `uv sync`: the environment installs.
- `uv run tuna_doctor`: the NVIDIA driver, and each GPU with its memory and
  compute capability (bf16 needs 8.0 or newer). If it reports an error (exit
  code 1), stop: `main.py` runs the same checks and won't start. Help the user
  fix it with [troubleshooting.md](./troubleshooting.md) before going on, and
  pass on any warning.
- `.env` at the repository root: which keys are set (`GEMINI_API_KEY`,
  `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `DEEPSEEK_API_KEY`, `HF_TOKEN`, ...).
  Check names only; never print the values.
- Port 8000 is free (vLLM serves the local model there by default). If it isn't,
  set `vllm_config.port` to a free port, or to `auto` to pick one at each start-up.
- Whether a CUDA compiler is available: `command -v nvcc`, or `$CUDA_HOME/bin/nvcc`.
  It's optional (see step 6); don't suggest installing one.

Example summary: "You have 1 GPU with 24 GB and a Gemini key, but no
Hugging Face token yet."

## Step 2: The task

Ask what they want to evolve:

- **A built-in example:** `linear_codes`, `linear_codes_tk`, `circle_packing`,
  `novelty_generator` or `agent_design` (see
  [config-files.md](./configuration/config-files.md#task-the-problem)). Use it
  as-is. `novelty_generator` and `agent_design` call an LLM in every
  evaluation: mention the API cost, and check the key they need
  (`agent_design`: `OPENAI_API_KEY`).
- **Their own problem:** read [new-task.md](./new-task.md), follow it to
  create the task, then come back here.

Then ask whether you may run and time one evaluation of the task's
`initial.py`; it gives a rough evaluation time for the run in step 4. Warn
first if the evaluator calls an LLM (`novelty_generator`, `agent_design`),
since that costs API credits. This evaluates it exactly as a run does:

```bash
dir=<scratch dir>/timing && mkdir -p "$dir/.hydra"
uv run main.py task@_global_=<task> --cfg job --resolve > "$dir/.hydra/config.yaml"
time uv run python shinka/eval_hydra.py --program_path <init_program_path> --results_dir "$dir/results"
```

Check that `$dir/results/correct.json` says `true`, and tell the user the time
and the baseline `combined_score` from `metrics.json`.

## Step 3: Models

TunaEvolve fine-tunes one local model (served with vLLM) and can mix it with
API models.

- **The local model** (a Hugging Face id, e.g. `google/gemma-3-4b-it`). It
  goes in two places, which must match:
  - `evo_config.llm_models` as `local-<id>`;
  - `training_config.model_id` as `<id>`, without the prefix.

  As a rule of thumb, full training needs about 16 bytes per parameter and
  LoRA about 2–3. Suggest a model that fits the GPU memory found in step 1.
  Gated models (e.g. Gemma) need `HF_TOKEN` and accepting the license on
  Hugging Face.
- **API models (optional).** Supported names are in
  `shinka/llm/models/pricing.py`. Each one needs its key in `.env`.
- **Embedding model.** Use `gemini-embedding-001` with a Gemini key, or
  `text-embedding-3-small` with an OpenAI key. Supported names are in
  `shinka/llm/embedding.py`. Without one (`embedding_model: null`),
  `OPENAI_API_KEY` is still required (see
  [evolution-config.md](./configuration/evolution/evolution-config.md#embedding_model)).
- **A model that isn't listed.** If the user wants a newer API or embedding
  model, offer to add it: an entry with its prices in the provider's dict in
  `pricing.py`, or in the provider's list and cost dict in `embedding.py`.
  Take the prices from the provider's pricing page. `local-` models need no
  entry.
- `evo_config.async_llm_client_config` has two lists with **one entry per
  model in `llm_models`**:
  - `max_parallel_queries`: how many queries can run at once;
  - `min_seconds_between_api_requests`: use a low value (e.g. 1) for the local
    model and a higher one for rate-limited APIs. Never 0.

  See [async-client-config.md](./configuration/evolution/async-client-config.md).
  Lists replace the evolution file's lists whole, so set both lists whenever
  `llm_models` changes.

## Step 4: Size of the run

Ask how big a run they want. Use the user's own numbers if they have them.

| Preset | `num_generations` | `num_branches_per_generation` | `num_islands` | `num_generations_per_period` |
|---|---|---|---|---|
| Smoke test | 2 | 2 | 1 | 1 |
| Small | 20 | 8 | 2 | 2 |
| Large | 100+ | 8–16 | 4 | 5 |

Also ask how much the machine can evaluate at once, to set
`max_parallel_jobs`; this depends on how much CPU or GPU each evaluation of
their task needs. It bounds the branches generating patches at once and paces
new generations, but more evaluations than that can overlap (see
[evolution-config.md](./configuration/evolution/evolution-config.md#max_parallel_jobs)).

If you timed the initial program in step 2, give a rough figure for the time
spent evaluating, assuming about `max_parallel_jobs` evaluations at once:

`num_generations × num_branches_per_generation × time of one evaluation / max_parallel_jobs`

Say clearly that it is rough: evaluations can overlap more than that, it
leaves out LLM queries, vLLM start-ups and training, and evolved programs can
be slower than the initial one.

### Safeguards for unattended runs

For a run that uses paid APIs or runs unattended on a cluster, suggest the two
safeguards (off by default, applied by `main.py` only). Details are in
[evolution-config.md](./configuration/evolution/evolution-config.md#run-safety).

- `evo_config.max_api_cost`: a cap, in USD, on the estimated API cost of the
  run, kept across restarts. The generations already started finish, so the
  final cost can go a little past it; costs are estimates, so suggest a
  margin below the real budget.
- `evo_config.max_failed_generations`: stop after this many generations in a
  row without a correct program (a wrong key, an unreachable model or a
  broken evaluation).

A stopped run writes `budget_stop.json` or `breaker_stop.json` to its results
directory, and neither trains nor starts another evolution period.

### Resuming a run

A run without training is resumed by launching it again with the same
`run_name` (see [run.md](./configuration/run.md#run_name)); a run with
training can't be resumed. Generations left half-finished count as finished.
A run whose task fingerprint changed is refused unless
`evo_config.allow_fingerprint_mismatch=true` (see
[evolution-config.md](./configuration/evolution/evolution-config.md#run_fingerprint)).

### What a run records

Each launch, first or resumed, appends a line to `run_launches.jsonl` in the
results directory and writes `launches/<NNN>/`: the resolved configuration,
the version of the code (the commit, and the uncommitted changes), the
packages installed, and the first generation the launch runs. The programs of
the local model are stamped with the training period of the weights that
wrote them. See "The output folder" in [overview.md](./overview.md).

Don't change the repository while a run is going, not even with a
`git checkout` or `git pull`: each evaluation job loads the code when it
starts, so a running run would evaluate its next programs with the new code,
and its launch record would describe the old one. Use a separate clone or git
worktree to work on the code during a run.

Never put secrets (API keys, tokens, passwords) in a configuration file or
on the command line: the configuration is printed, logged and saved with each
launch, as it is. Secrets go in `.env` at the repository root, which is
loaded at launch and passed on to the vLLM server. The key of the vLLM server
itself is read from the variable named by `vllm_config.api_key_env_name`
(`VLLM_API_KEY` by default).

Keep the output folders of runs out of the repository and of the tasks'
folders, or in folders git ignores (the default `results/` is): a launch
skips the folders of other runs when it records the code, with a warning.

Suggest `evo_config.copy_source_code=true` if the user wants a copy of the
code with each launch (about 6 MB: `shinka/`, `configs/`, `main.py`,
`pyproject.toml`, `uv.lock` and the task's folders), e.g. because the
repository may be deleted or rewritten before the results are analysed. It is
off by default; without git, the code is always copied.

### Following a run from another machine

A run's database (`evolution_db.sqlite`) can be read safely only on the
machine that runs it: SQLite can't share it across machines, even on a shared
file system. To follow the run from elsewhere, e.g. a cluster's login node,
the runner can copy it at intervals into snapshots, which
`tuna_status` and `tuna_export` read from any machine that sees the output
folder. They are off by default.

Suggest them when the run goes on Bolt, or on any other platform where the
user will check on it from a machine other than the one it runs on, or will
analyse it while it runs: `db_config.snapshot_interval_minutes=10`. Also:

- `db_config.snapshot_keep` (3): the number of snapshots kept. Each one is a
  full copy of the database, embeddings included, so the run uses that many
  times its size on disk; the log gives the size and time of each snapshot.
- `db_config.snapshot_dir`: where they go, `<output_dir>/snapshots/` by
  default; a relative path is relative to the output folder. It must be the
  run's own folder: older snapshots in it are deleted.

A snapshot is also taken at the end of each evolution period and when the run
stops, early or not. Then, with the run's output folder:

```bash
uv run tuna_status <output_dir>              # its state: progress, best program, cost, models...
uv run tuna_status <output_dir> --watch 60   # again every minute; --json for scripts
uv run tuna_export <output_dir> -o programs.jsonl   # one JSON object per program
uv run tuna_export <output_dir> --improvements      # only the programs that improved the best score
```

`tuna_export --with-code` adds the code of each program. `--db <path>` reads
another database than the newest snapshot, e.g. that of a stopped run. Never
use it on the live database of a running run from another machine, nor open
that database there in any other way (the web UI, `sqlite3`,
`load_programs_to_df`): use a snapshot. See "The output folder" in
[overview.md](./overview.md) for what the commands show.

## Step 5: Training

Ask only:

- **Train or not** (`training_config.evotune.training_enabled`). Without
  training this is plain evolution with the models in `llm_models`, and
  `training_config.model_id` is ignored. If none of them is a `local-` model,
  no vLLM server is started and no GPU is needed.
- **How often** (`num_generations_per_period`): the number of generations
  between training periods. It comes from the preset.
- **LoRA** (`training_config.lora.enabled`). Recommend it unless the GPU
  comfortably fits full training. The default `target_modules`
  (`q/k/v/o_proj`) suit Llama-, Gemma- and Qwen-style models; check the
  model's architecture otherwise.

Set the precision yourself: `bf16: true, fp16: false` on GPUs with compute
capability 8.0 or newer (Ampere: A100, RTX 30xx and newer), otherwise the
reverse. Never enable both, and always write both: the class defaults to
`fp16: true` (see [hardware-config.md](./configuration/training/hardware-config.md)).
Leave the DPO `hyperparameters` at their defaults unless the user asks.

If training may not fit in GPU memory (e.g. a 12B model on a 48 GB GPU), set
`hardware.gradient_checkpointing: true` and lower `hyperparameters.batch_size`
(down to 1), raising `gradient_accumulation_steps` to keep
`batch_size × gradient_accumulation_steps` the same. Large vocabularies
(Gemma: 262K tokens) make the batch size matter more.

With several GPUs, leave `training_config.distributed.strategy: auto`, and
set `ddp` or `fsdp` only if the user asks or `auto` runs out of memory (see
[distributed-config.md](./configuration/training/distributed-config.md)).

## Step 6: Inference (vLLM)

Set these from step 1 rather than asking:

- `tensor_parallel_size`: the number of GPUs (must divide the model's number
  of attention heads). Keep `pipeline_parallel_size: 1` on a single node.
- `max_model_len`: the maximum context (prompt + reply) vLLM accepts, e.g.
  `8K` (default) or `16384`. Large programs need more; it can't exceed the
  model's context length, and it should be at least
  `hyperparameters.max_length` (see
  [vllm-config.md](./configuration/inference/vllm-config.md#max_model_len)).
  If vLLM fails to start with a KV cache memory error, lower it.
- `gpu_memory_utilization`: keep `0.9` unless something else uses the GPU.
  Removing it uses vLLM's default (0.92 in vLLM 0.32).
- Other `vllm serve` flags go in `extra_args`, by name without the dashes, and
  environment variables of the server in `env` (see
  [vllm-config.md](./configuration/inference/vllm-config.md#extra_args)). Only
  add them if the user asks. For models that think (e.g. Qwen3), see
  [Models that think](./configuration/inference/vllm-config.md#models-that-think).
- **FlashInfer sampling (optional).** TunaEvolve starts vLLM with
  `VLLM_USE_FLASHINFER_SAMPLER=0`, because FlashInfer's sampling kernel is
  compiled with `nvcc` at startup and the run fails without it. If step 1
  found `nvcc` (CUDA 12.9 or newer within CUDA 12) and the GPUs have compute
  capability 8.0 or newer, offer to turn it on by adding
  `VLLM_USE_FLASHINFER_SAMPLER=1` to `.env` at the repository root (it's read
  at launch, like the API keys; a value set in the shell takes precedence).
  Mention that it makes sampling somewhat faster, that the first vLLM start-up
  takes a few extra minutes while the kernel compiles (it's cached afterwards),
  and that it applies to every run from this checkout: if it's shared between
  machines, all of them need `nvcc`. To turn it on for one run only, set it in
  the variant file instead, under `vllm_config.env` (it takes precedence over
  `.env` and the shell).
  Don't make the user load a CUDA module to get `nvcc`: that also
  changes `LD_LIBRARY_PATH` (see [troubleshooting.md](./troubleshooting.md)).

## Step 7: Write, check and launch

Write `configs/variant/<name>.yaml`, overriding only what differs from the
defaults (Hydra merges it with the files it selects):

```yaml
defaults:
  - override /database@_global_: island_small
  - override /evolution@_global_: tuna_small_budget
  - override /task@_global_: linear_codes
  - override /cluster@_global_: local
  - override /training@_global_: dpo
  - override /inference@_global_: single_gpu
  - _self_

variant_suffix: "_<name>"

evo_config:
  num_generations: 20
  llm_models:
    - "local-google/gemma-3-4b-it"
  async_llm_client_config:
    max_parallel_queries: [4]
    min_seconds_between_api_requests: [1]

training_config:
  model_id: "google/gemma-3-4b-it"

vllm_config:
  max_model_len: 8K
```

Before launching, check:

- [ ] With training, `training_config.model_id` matches a `local-` entry in
  `llm_models`, and no other `local-` model is used (one vLLM server serves one
  model). Without training, at most one `local-` model is used.
- [ ] The `async_llm_client_config` lists have one entry per model.
- [ ] `patch_type_probs` has one entry per `patch_types` entry and sums to 1.
- [ ] Every API model and the embedding model has its key in `.env`.
- [ ] Only one of `bf16` and `fp16` is true.
- [ ] The port in `vllm_config` (8000 by default) is free, or it's `auto`.
- [ ] The resolved configuration is what you expect:
  `uv run main.py variant@_global_=<name> --cfg job` prints it without
  running anything.

Recap the run in two or three plain sentences, then suggest a smoke test first:

```bash
uv run main.py variant@_global_=<name> evo_config.num_generations=2 training_config.evotune.num_generations_per_period=1
```

Then give the full command:

```bash
uv run main.py variant@_global_=<name>
```

Note that the default groups must be overridden with their `@_global_` package
on the command line (`variant@_global_=...`, `inference@_global_=...`); plain
`variant=...` fails. Results go to `results/<exp_name>/<timestamp>_<name>/`; vLLM logs go
to `vllm_logs/` inside it, in a folder per evolution period with training
(`vllm_logs/period_0/`, ...). Progress can be watched with
`uv run shinka_visualize` (see [../webui.md](../webui.md)) on the machine that
runs it, or with `uv run tuna_status` from another one (see "Following a run
from another machine" above).

## Common errors

| Symptom | Likely cause |
|---|---|
| `The trained model id was ... but it was not found` | `model_id` doesn't match the `local-` entry in `llm_models`. |
| `several local models` or `local models other than the trained model` | The configuration uses more `local-` models than the one vLLM server serves (see the checklist in step 7). |
| `Can't start the vLLM server at ...: another process is listening on port ...` | Something else uses the port, e.g. a vLLM server left over from an earlier run: stop it, or set `vllm_config.port` (or `auto`). |
| `Could not find nvcc` in `vllm.err` | `VLLM_USE_FLASHINFER_SAMPLER=1` is set (in `.env`, the shell or `vllm_config.env`) on a machine without a CUDA compiler: remove it. See [troubleshooting.md](./troubleshooting.md). |
| vLLM times out or exits early | Not enough GPU memory: lower `max_model_len`, use a smaller model, or check `vllm.err` under `vllm_logs/` in the run's directory. If the message says the logs show a CUDA error, see [troubleshooting.md](./troubleshooting.md). |
| `main.py` stops before printing the configuration, with a "CUDA environment" report | A driver or GPU problem found at startup: see the report and [troubleshooting.md](./troubleshooting.md). |
| CUDA out of memory during training | Enable LoRA, set `gradient_checkpointing: true`, lower `batch_size` (raise `gradient_accumulation_steps`), or use more GPUs with `fsdp`. Lowering `max_length` also helps, but pairs longer than it are dropped or cut short: check the training warnings. |
| `preference pairs are not trained on` or `have replies cut short` | Their prompt and reply are longer than `max_length`: raise it to the longest pair the warning reports. |
| `Resuming training is not supported` | `base_output_dir` already has checkpoints; use a new run name. |
| `was started with a different run fingerprint` | The resumed run's task, objective or evaluation budget changed (the message lists what). Use a new results directory, or set `evo_config.allow_fingerprint_mismatch=true` if the change is intended. |
| `tuna_status` or `tuna_export` says `No database snapshot in ...` | The run doesn't take snapshots: set `db_config.snapshot_interval_minutes` at its next launch (a resumed run takes them from then on). On the machine that runs it, or once it has stopped, `tuna_export --db <output_dir>/evolution_db.sqlite` reads the database itself. |
| The run ends early with `budget_stop.json` or `breaker_stop.json` in its directory | `max_api_cost` was reached, or `max_failed_generations` generations in a row had no correct program: the file says which. For the breaker, check the API keys, the models and the evaluation. |
| `Found the logs of ... training period(s)` | `log_dir` already has the training logs of another run; use a new run name. |
| `KeyError: 'GEMINI_API_KEY'` (or similar) | Key missing from `.env`. |
| 401 / gated repository on download | `HF_TOKEN` missing or the model's license not accepted. |
