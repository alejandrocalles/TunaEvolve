# Configuring a TunaEvolve run (guide for Claude)

This file is written for Claude. When a user asks to be walked through it,
interview them and produce a working configuration for a TunaEvolve run.
For the meaning of each option, see [overview.md](./overview.md) and
[../configuration.md](../configuration.md).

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
  on the task. The only estimate allowed is the lower bound from timing the
  initial program (steps 2 and 4). If it matters, ask the user what budget
  they have.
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

- **A built-in example:** `linear_codes`, `circle_packing`, `agent_design` or
  `novelty_generator` (see `configs/task/`). Use it as-is.
- **Their own problem:** read [new-task.md](./new-task.md), follow it to
  create the task, then come back here.

Then ask whether you may run and time one evaluation of the task's
`initial.py`; it gives a lower bound for the run time in step 4. Warn first if
the evaluator calls an LLM (e.g. `novelty_generator`), since that costs API
credits. This evaluates it exactly as a run does:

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
  `shinka/llm/embedding.py`.
- **A model that isn't listed.** If the user wants a newer API or embedding
  model, offer to add it: an entry with its prices in the provider's dict in
  `pricing.py`, or in the provider's list and cost dict in `embedding.py`.
  Take the prices from the provider's pricing page. `local-` models need no
  entry.
- `evo_config.async_llm_client_config` has two lists with **one entry per
  model in `llm_models`**:
  - `max_parallel_queries`: how many queries can run at once;
  - `min_seconds_between_api_requests`: use a low value (e.g. 1) for the local
    model and a higher one for rate-limited APIs.

## Step 4: Size of the run

Ask how big a run they want. Use the user's own numbers if they have them.

| Preset | `num_generations` | `num_branches_per_generation` | `num_islands` | `num_generations_per_period` |
|---|---|---|---|---|
| Smoke test | 2 | 2 | 1 | 1 |
| Small | 20 | 8 | 2 | 2 |
| Large | 100+ | 8–16 | 4 | 5 |

Also ask how many evaluations can run at the same time (`max_parallel_jobs`);
this depends on how much CPU or GPU each evaluation of their task needs.

If you timed the initial program in step 2, give a lower bound for the time
spent evaluating:

`num_generations × ceil(num_branches_per_generation / max_parallel_jobs) × time of one evaluation`

Say clearly that it is a lower bound: it leaves out LLM queries, vLLM
start-ups and training, and evolved programs can be slower than the initial
one.

### Safeguards for unattended runs

For a run that uses paid APIs or runs unattended on a cluster, suggest the two
safeguards. Both are off by default, and only `main.py` applies them:
`shinka_launch` ignores them, with a warning, and doesn't check the run
fingerprint either.

- `evo_config.max_api_cost`: a cap on the estimated API cost of the run, in
  the unit of the pricing table (`shinka/llm/models/pricing.py`, USD). Once it
  is reached, no new generation starts; the generations already started
  finish, so the final cost can go a little past the cap. The cost is rebuilt
  from the database when a run is resumed, so a restart doesn't reset it.
  Costs are estimates from token counts: keep a margin below the real budget.
- `evo_config.max_failed_generations`: stop after this many completed
  generations in a row without a correct program, the sign of a wrong key, an
  unreachable model or a broken evaluation. Only the generations of the
  current process count, so a restart after a fix starts afresh.

A stopped run writes `budget_stop.json` or `breaker_stop.json` to its results
directory, with the reason, the generations completed and the cost. It
neither trains nor starts another evolution period.

### Resuming a run

A run without training is resumed by launching it again with the same
`run_name` (its directory is `results/<exp_name>/<run_name><variant_suffix>`).
A run with training can't be resumed: its checkpoints would be overwritten
(see the common errors). Generations left half-finished by the stopped
process count as finished. A results directory whose database has
no program yet (the run stopped during generation 0) starts a new run.

The task's `evo_config.run_fingerprint` (see [new-task.md](./new-task.md))
is stamped into the database: a run is not resumed if it changed, since its
scores would not be comparable. If the change is intended, set
`evo_config.allow_fingerprint_mismatch=true`.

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
reverse. Never enable both. Leave the DPO `hyperparameters` at
their defaults unless the user asks.

If training may not fit in GPU memory (e.g. a 12B model on a 48 GB GPU), set
`hardware.gradient_checkpointing: true` and lower `hyperparameters.batch_size`
(down to 1), raising `gradient_accumulation_steps` to keep the same effective
batch (`batch_size × gradient_accumulation_steps`). Models with a large
vocabulary (Gemma: 262K tokens) need memory for the logits of every token of
the batch, so the batch size matters more for them.

With several GPUs, leave `training_config.distributed.strategy: auto`: it
trains with DDP (one process and a full copy of the model per GPU) with LoRA,
and with FSDP (the model sharded across the GPUs) for full training or when
the weights take more than half a GPU in the dtype they are trained in. Set `ddp` or `fsdp` only if the user
asks or `auto` runs out of memory (DDP needs the whole training state to fit
on one GPU; FSDP doesn't). `batch_size × gradient_accumulation_steps` stays
the number of pairs per update, whatever the number of GPUs.

## Step 6: Inference (vLLM)

Set these from step 1 rather than asking:

- `tensor_parallel_size`: the number of GPUs (must divide the model's number
  of attention heads). Keep `pipeline_parallel_size: 1` on a single node.
- `max_model_len`: the maximum context (prompt + reply) vLLM accepts, e.g.
  `8K` (default) or `16384`. Prompts include the parent program and the
  inspirations, so large programs need more. It can't exceed the model's own
  context length, and longer contexts use more GPU memory. If vLLM fails to
  start with a KV cache memory error, lower it.
- `gpu_memory_utilization`: keep `0.9` unless something else uses the GPU.
  Removing it uses vLLM's default (0.92 in vLLM 0.32).
- Other `vllm serve` flags go in `extra_args`, by name without the dashes, and
  environment variables of the server in `env` (see
  [overview.md](./overview.md#2-inference-config)). Only add them if the user
  asks.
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
`uv run shinka_visualize` (see [../webui.md](../webui.md)).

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
| The run ends early with `budget_stop.json` or `breaker_stop.json` in its directory | `max_api_cost` was reached, or `max_failed_generations` generations in a row had no correct program: the file says which. For the breaker, check the API keys, the models and the evaluation. |
| `Found the logs of ... training period(s)` | `log_dir` already has the training logs of another run; use a new run name. |
| `KeyError: 'GEMINI_API_KEY'` (or similar) | Key missing from `.env`. |
| 401 / gated repository on download | `HF_TOKEN` missing or the model's license not accepted. |
