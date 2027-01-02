# `EvolutionConfig`

The evolution loop: how many generations and branches, which models write the
patches and with what sampling parameters, what the prompts contain, and
when the run stops.

| | |
|---|---|
| Class | `shinka.core.EvolutionConfig` ([`shinka/core/runner.py`](../../../../shinka/core/runner.py)) |
| YAML key | `evo_config` |
| Set in | `configs/evolution/*.yaml`; the task file (`task_sys_msg`, `language`, `init_program_path`, `run_fingerprint`, ...); `configs/cluster/*.yaml` (`job_type`); `configs/tuna_config.yaml` (run safety) |
| Read by | `TunaEvolutionRunner` (`main.py`); `EvolutionRunner` (`shinka_launch`) |
| Origin | ShinkaEvolve. TunaEvolve added `async_llm_client_config`, `novelty_async_llm_client_config`, the run-safety fields and `copy_source_code` |

> **Use `configs/evolution/tuna_small_budget.yaml`** (or a copy of it) with
> `main.py`. The other files in `configs/evolution/` were written for
> ShinkaEvolve and lack `async_llm_client_config`, which `TunaEvolutionRunner`
> requires.

```yaml
evo_config:
  _target_: shinka.core.EvolutionConfig
  num_generations: 20
  num_branches_per_generation: 8
  max_parallel_jobs: 4
  patch_types: ["full", "diff"]
  patch_type_probs: [0.5, 0.5]
  max_patch_attempts: 10
  llm_models:
    - "gemini-3-flash-preview"
    - "local-google/gemma-3-12b-it"
  async_llm_client_config:
    _target_: shinka.llm.AsyncClientConfig
    max_parallel_queries: [4, 4]
    min_seconds_between_api_requests: [10, 1]
  embedding_model: "gemini-embedding-001"
  results_dir: ${output_dir}
```

## How a generation runs

Knowing the loop of `TunaEvolutionRunner` makes most parameters easier to
follow:

1. **Generation 0** evaluates the initial program (`init_program_path`) once.
   The database copies it to every island.
2. **Each later generation** samples *one* parent and its inspirations from
   the database, and builds *one* prompt from them (the patch type is drawn
   here too). It then starts `num_branches_per_generation` branches, all with
   that same prompt. DPO needs several replies to the same prompt to build
   preference pairs, which is why TunaEvolve shares the prompt, where
   ShinkaEvolve samples a new one for each program.
3. **Each branch** draws a model and its sampling parameters, then asks for a
   patch. It retries with error feedback up to `max_patch_attempts` times.
   If an embedding model is set, it may also regenerate the patch up to
   `max_novelty_attempts` times when the patch is too similar to existing
   programs. The resulting program is then submitted as an evaluation job.
4. **Each evaluated program** is added to the database, valid or not: every
   branch adds exactly one program, so a generation is complete once it has
   `num_branches_per_generation` of them.
5. **Generations overlap.** A new generation can start before the previous
   one is complete (see `max_parallel_jobs`). Its parent is sampled from the
   database as it is at that moment.

## Task and program

### `task_sys_msg`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | set by each task; `null` in `linear_codes_tk` (built by `task_msg_builder`) |

The description of the problem, placed first in the system message of every
prompt. The prompt then adds the instructions of the patch type and, if any,
the meta-recommendations. Without it, a generic message is used
("You are an expert software engineer..."), which rarely gives good results.

It should state the role, what the program must do, how it is scored, what
may be changed, the available imports, and the limits (time, memory). See
[new-task.md](../../new-task.md#step-4-write-configstasknameyaml) for a
checklist.

- The message is part of every prompt, so it is part of every preference pair
  and counts toward `training_config.hyperparameters.max_length` and
  `vllm_config.max_model_len`.
- With `init_program_path: null`, it is also the task description given to
  the model that writes the initial program.
- A task can build it in Python with `task_msg_builder`
  ([task.md](../task.md#task_msg_builder)); `task_sys_msg` must then be
  `null`.

### `language`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"python"` | `python` in every task |

The language of the evolved programs: `python`, `cpp`, `cuda`, `rust`,
`swift`, `json` or `json5`; any other value is refused at start-up. It sets
the extension of each program file (`main.py`, `main.cpp`, `main.cu`, ...),
the language named in the prompts, the code fences the model is asked to use
(```` ```python ````), and the comment markers of the evolve blocks (`#` for
Python, `//` otherwise).

### `init_program_path`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `"initial.py"` | set by each task, e.g. `examples/linear_codes/initial.py` |

The initial program, copied to `gen_0_branch_0/main.<ext>` and evaluated as
generation 0. The path is relative to the folder `main.py` is launched from.
Only the code between `EVOLVE-BLOCK-START` and `EVOLVE-BLOCK-END` can be
changed by patches.

It can also be a mapping with `_target_`, a function that returns the path:
`novelty_generator` uses `shinka.utils.add_evolve_markers` to add the markers
to a file that lacks them.

With `null`, the model writes the initial program from `task_sys_msg`. It
has up to `max_patch_attempts` tries to return a code block, and the code is
wrapped in evolve markers. Its cost counts toward `max_api_cost`.

**The initial program should be correct.** The parent of every generation
comes from the correct programs of an island. Until every island has one,
each generation reuses the initial program as its parent without
inspirations, and the novelty check is skipped.

### `results_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | `${output_dir}` |

The folder of the run: the database (`db_config.db_path` inside it), one
folder per program (`gen_<g>_branch_<b>/`, with `main.<ext>`, the patch, and
`results/`), `best/` (a copy of the best program's folder), `evolution_run.log`,
`experiment_config.yaml`, `meta_memory.json`, stop records, the records of
each launch (`run_launches.jsonl` and `launches/`, see
[`copy_source_code`](#copy_source_code)) and the database snapshots (see
[database-config.md](../database/database-config.md#snapshots)).

Keep it `${output_dir}`: evaluation jobs find the run's configuration by
looking for `.hydra/` above their results folder (see
[task.md](../task.md#evaluate_function)). If the folder already has a database
with programs, the run is resumed. With `None`, a new `results_<timestamp>`
folder is made in the working directory and the run is never resumed.

### `job_type`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"local"` | `slurm_conda` in the tasks, overridden to `local` by `cluster/local.yaml` |

How evaluation jobs are run: `local`, `slurm_conda` or `slurm_docker`. It must
match the class of `job_config`: `LocalJobConfig`, `SlurmCondaJobConfig` or
`SlurmDockerJobConfig`. The cluster group sets both, so this rarely needs to
be set by hand. See [jobs/job-config.md](../jobs/job-config.md).

## Size and parallelism

### `num_generations`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `10` | `20` (`tuna_small_budget`, `small_budget`), `300` (`large_budget`) |

The number of generations of the run, **generation 0 included**: with `20`,
the run evaluates the initial program and then 19 evolved generations of
`num_branches_per_generation` programs each.

With training, it also sets the number of training periods: training happens
after every `num_generations_per_period` generations, but not after the last
evolution period. With `num_generations: 20` and `num_generations_per_period: 2`,
there are 9 training periods. When resuming a run, raise it to continue past
the previous target.

`0` evaluates nothing and exits.

### `num_branches_per_generation`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `6` | `8` (`tuna_small_budget`), `3` (`small_budget`) |

The number of programs each generation produces from its single prompt. This
is the main lever of the DPO dataset: preference pairs are only made between
the replies to the same prompt, so more branches means more pairs per
generation, and more chances to get both good and bad replies. It also
multiplies the number of LLM queries and evaluations.

With 1 branch, a generation has no other reply to pair with, so only failed
first replies can give pairs (see
[evotune-config.md](../training/evotune-config.md#how-preference-pairs-are-built)).
Use at least 4 with training.

### `max_parallel_jobs`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `2` | `4` (`tuna_small_budget`), `1` (`small_budget`) |

With `TunaEvolutionRunner`, this bounds two things:

- **The branches generating a patch at once.** A branch holds one of
  `max_parallel_jobs` slots while it queries the model, applies the patch and
  checks its novelty. It releases the slot when it submits its evaluation.
- **When a new generation starts.** A new generation starts only when the
  number of evaluations in flight, plus the branches waiting for a slot, is
  below `max_parallel_jobs`.

It doesn't directly bound the evaluations in flight. The branches of a
generation submit their evaluations as their patches come in, and these can
overlap with the next generation's, so more than `max_parallel_jobs`
evaluations may run at once. Leave room for that when the evaluations are
heavy.

The number of LLM queries at once is bounded separately, per model, by
`async_llm_client_config.max_parallel_queries`. A value below
`num_branches_per_generation` makes the branches of a generation wait for
each other.

With ShinkaEvolve's `EvolutionRunner`, it is the number of evaluation jobs
running at once.

## Patches

### `patch_types`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str]` | `["diff"]` | `["full", "diff"]` (`tuna_small_budget`); `["diff", "full", "cross"]` (`large_budget`) |

The kinds of change the model is asked for. One is drawn per generation (all
its branches share it):

- `diff`: targeted edits to the evolve block, as `SEARCH`/`REPLACE` blocks.
  Cheaper in output tokens, and keeps most of the parent. Edits that don't
  match the parent's code fail to apply, which costs a patch attempt.
- `full`: the whole evolve block rewritten, in a code block. Allows larger
  changes. Its instructions are drawn from a few variants, for variety.
- `cross`: a full rewrite that combines the parent with the inspirations,
  shown as the programs to cross over. It is skipped, and the other types'
  probabilities renormalized, when the generation has no inspirations.
  Meta-recommendations aren't added to its prompt.

`paper` is reserved and fails.

For DPO, a mix of types gives the model pairs of both formats. The pairs of a
generation all have the same type, since it is drawn per generation.

### `patch_type_probs`

| Type | Default | In `configs/` |
|---|---|---|
| `list[float]` | `[1.0]` | `[0.5, 0.5]` |

The probability of each entry of `patch_types`, in the same order. It must
have one entry per type and sum to 1 (to within 1e-6), or the runner refuses
to start.

### `max_patch_attempts`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `5` | `10` (`tuna_small_budget`), `3` (`large_budget`) |

How many times a branch may ask for a patch before it gives up. After a reply
that can't be applied (no change, a diff that doesn't match, no code block),
the next attempt continues the conversation with the error ("The previous
edit was not successful..."). A failed query, an empty reply or a reply cut
off by the output limit also uses an attempt. The same query is then sent
again, without feedback. If every attempt fails, the branch still submits
its program. It is recorded as a failed program, so the generation stays
complete.

The same limit applies to the attempts at writing the initial program when
`init_program_path` is `null`.

**For training,** only the first reply to the original prompt is used. A
valid first reply becomes a chosen or rejected sample, and an invalid one a
rejected sample. Replies to error feedback are never trained on. More attempts
give evolution more valid programs, not more training data.

### `max_patch_resamples`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `3` | `3` (`large_budget`) |

**Ignored by `TunaEvolutionRunner`.** With ShinkaEvolve's `EvolutionRunner`,
it's the number of times a new parent and new inspirations are sampled after
all patch attempts fail. TunaEvolve keeps one prompt per generation, so it
never resamples. The value is still shown in the patch tables of the log.

## Models

### `llm_models`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str]` | `["azure-gpt-4.1-mini"]` | `["gemini-3-flash-preview", "local-google/gemma-3-12b-it"]` (`tuna_small_budget`) |

The models that write the patches. Each branch draws one (see
`llm_dynamic_selection`). Each name is resolved in
[`shinka/llm/client.py`](../../../../shinka/llm/client.py):

- **API models:** the names listed in
  [`shinka/llm/models/pricing.py`](../../../../shinka/llm/models/pricing.py)
  (Anthropic, OpenAI, Gemini, DeepSeek; `bedrock/...` names; `azure-<name>` for
  Azure OpenAI, which follows the rules and prices of the OpenAI model `<name>`
  unless it's listed in `AZURE_MODELS`). Each needs its key in `.env`. The pricing table is also what
  API costs are estimated from.
- **The local model:** `local-<Hugging Face id>`, e.g.
  `local-google/gemma-3-12b-it`, served by the vLLM server that TunaEvolve
  starts (see [vllm-config.md](../inference/vllm-config.md)).

With training, exactly one `local-` model may be used, the trained one:
`training_config.model_id` must be its id without the prefix. Without
training, at most one `local-` model may be used, since a single vLLM server
is started. Both are checked before generation 0.

**Mixing API and local models** is allowed: the replies of every model in a
generation are paired for DPO, so replies from a stronger API model become
chosen samples the local model is trained toward. The local model is then
trained on replies it didn't write (off-policy data).

Each entry needs a matching entry in both lists of
`async_llm_client_config`.

### `llm_kwargs`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | not set (`tuna_small_budget`); `temperatures` and `max_tokens` in `medium_budget` and `large_budget` |

Sampling parameters, passed to the LLM client as keyword arguments. Each
branch draws a model, then that model's values, once, and keeps them for all
its attempts. The recognized keys:

| Key | Default | Meaning |
|---|---|---|
| `temperatures` | `0.75` | a number (int or float) or a list to draw from. Reasoning models (OpenAI reasoning models, Claude Haiku 4.5, Gemini, DeepSeek) get `1.0` instead, and Claude models with adaptive thinking, which reject sampling parameters, get none |
| `max_tokens` | `4096` | a number or a list: the output limit. Thinking Claude models are capped at 16384 |
| `reasoning_efforts` | `"auto"` | a string or a list: `auto` (the model's default) or an effort. OpenAI reasoning models, Claude models with adaptive thinking, and DeepSeek get it as their effort. Claude Haiku 4.5 and Gemini 2.5 Flash-Lite get a thinking budget (`low`, `medium`, `high`, `max`: 2048, 4096, 8192 or 16384 tokens), and Gemini 3 and later a thinking level (see [Per-model values](#per-model-values)). Other models ignore it |
| `model_sample_probs` | uniform | a list, one probability per model of `llm_models`, summing to 1. Only used when `llm_dynamic_selection` is `null` |
| `model_kwargs` | none | values for particular models: see [Per-model values](#per-model-values) and [Turning thinking on or off](#turning-thinking-on-or-off) |

```yaml
evo_config:
  llm_kwargs:
    temperatures: [0.0, 0.5, 1.0]
    max_tokens: 16384
    model_sample_probs: [0.25, 0.75]
```

- A key not listed here fails at start-up with a `TypeError`. The values are
  also checked at start-up, when the LLM clients are created: a value of the
  wrong type, an empty list, or an effort that a model with a thinking budget
  or level doesn't accept fails then.
- For the local model, a reply cut off at `max_tokens` is *incomplete*. It
  uses a patch attempt and isn't stored, so it's never trained on. The prompt
  plus `max_tokens` must also fit within `vllm_config.max_model_len`.
- For DPO, `temperatures` controls how different the replies of a generation
  are. With a temperature of 0, the local model's branches give near-identical
  replies, and few useful pairs.

#### Per-model values

`temperatures`, `max_tokens` and `reasoning_efforts` apply to every model. To
give a model its own values, add it under `model_kwargs`. Once a branch has
drawn a model, each of its parameters is drawn from that model's entry, or
from the global value if the entry doesn't set it.

```yaml
evo_config:
  llm_models:
    - "deepseek-flash"
    - "gpt-6.1-terra"
    - "bedrock/us.anthropic.claude-sonnet-5-5"
  llm_kwargs:
    temperatures: [0.0, 0.5, 1.0]  # global values
    max_tokens: 16384
    model_kwargs:
      deepseek-flash:
        thinking: off              # see below; without thinking it takes a temperature
        temperatures: [0.2, 0.8]   # drawn from this list instead
      gpt-6.1-terra:
        reasoning_efforts: [low, high]
      "bedrock/us.anthropic.claude-sonnet-5-5":  # quote names with ':' or '/'
        max_tokens: 8192
```

- Each key of `model_kwargs` must be a model of the matching list
  (`llm_models`, `meta_llm_models` or `novelty_llm_models`), and each entry
  may only set `temperatures`, `max_tokens`, `reasoning_efforts` and
  `thinking`. Anything else fails at start-up.
- The rules above still apply: a reasoning model keeps a temperature of 1.0,
  a thinking Claude model keeps the 16384 cap, and a thinking budget that
  doesn't fit within `max_tokens` falls back to 1024 tokens. An entry that
  one of these rules changes or ignores is reported with a warning at
  start-up.
- Gemini 3 and later take a thinking level instead of a budget. Their
  efforts, the global ones included, must be levels the model accepts (see
  `GEMINI_THINKING_LEVELS` in
  [`shinka/llm/models/pricing.py`](../../../../shinka/llm/models/pricing.py)),
  `auto` for its default level, or `max` for its highest. Any other effort
  fails at start-up.

#### Turning thinking on or off

Without a setting, a model thinks as its provider's default, with
`reasoning_efforts` deciding how much. `auto` keeps the provider's default,
so Claude Opus 4.6–4.8 and Sonnet 4.6, which think only when asked, don't
think with `auto`. To choose for a model, set `thinking` in its
`model_kwargs` entry: `on`, `off`, or `default`.

```yaml
evo_config:
  llm_kwargs:
    model_kwargs:
      deepseek-v4-pro:
        thinking: off               # YAML reads on/off as true/false; both work
      claude-haiku-4-5:
        thinking: on
        reasoning_efforts: medium   # budget-based Claude models need an effort
```

What each setting sends depends on the provider. A model that can't follow
its setting fails at start-up. Claude models on Bedrock follow the rules of
the same model on the Claude API, and an Azure deployment of a model in the
OpenAI catalog (`azure-gpt-6.2-sol`, ...) those of the OpenAI model.

| Models | `thinking: on` | `thinking: off` |
|---|---|---|
| Claude Opus 4.6–4.8, Sonnet 4.6 | `thinking: {type: adaptive}` | `{type: disabled}` |
| Claude Opus 5, Sonnet 5, Haiku 5.5 | `{type: adaptive}` | `{type: disabled}` (Opus 5 and Haiku 5.5: efforts up to `high`) |
| Claude Sonnet 5.5 | `{type: adaptive}` | `{type: between_tools}` (efforts up to `high`) |
| Claude Opus 5.5, Fable 5 / 5.1 / 5.2 | `{type: adaptive}` | fails: always thinks |
| Claude Haiku 4.5 | a budget from `reasoning_efforts` (not `auto`) | no thinking; `temperatures` apply |
| OpenAI models in `NO_REASONING_OAI_MODELS` | `reasoning_efforts` (not `auto` or `none`) | `reasoning.effort: none` |
| Other OpenAI reasoning models | the model's default | fails |
| Gemini 2.5 Flash-Lite | a budget from `reasoning_efforts`; `auto` means dynamic thinking | `thinking_budget: 0`; `temperatures` apply |
| Gemini 3 and later | the model's default | fails: always thinks |
| DeepSeek (`deepseek-flash`, `deepseek-v4-pro`) | `thinking: {type: enabled}` | `{type: disabled}`; `temperatures` apply |
| Models that don't think | fails | nothing to do |
| `local-` models | fails | fails: set `enable_thinking` on the vLLM server instead (see [Models that think](../inference/vllm-config.md#models-that-think)) |

The model lists live in
[`shinka/llm/models/pricing.py`](../../../../shinka/llm/models/pricing.py).
If you know another OpenAI model accepts `reasoning.effort: none`, add it to
`NO_REASONING_OAI_MODELS`.

### `llm_dynamic_selection`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| BanditBase \| None` | `None` | `null` (`tuna_small_budget`); `ucb` (`medium_budget`, `large_budget`) |

How each branch's model is drawn from `llm_models`:

- `null`: at random, uniformly or with `llm_kwargs.model_sample_probs`.
- `ucb` (or `ucb1`, in any case): an asymmetric UCB1 bandit
  (`shinka.llm.AsymmetricUCB`) that learns which models improve their
  parents, and draws them more often. A program's reward is its score minus a
  baseline, by default the best of its parent's score and the initial
  program's score. Negative rewards count as 0, and failed programs get the
  worst reward. Models that haven't been tried yet are drawn first.
- From Python, an instance of a `BanditBase` subclass.

With training, a bandit shifts the share of branches between the local model
and the API models as the local model improves or not. This changes the mix
of the DPO data from one period to the next.

### `llm_dynamic_selection_kwargs`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | not set |

Keyword arguments of `AsymmetricUCB`, with `llm_dynamic_selection: ucb`
([`shinka/llm/dynamic_sampling.py`](../../../../shinka/llm/dynamic_sampling.py)).
The arms are the models of `llm_models`: don't pass `arm_names` or `n_arms`.

| Key | Default | Meaning |
|---|---|---|
| `exploration_coef` | `1.0` | weight of the UCB exploration bonus |
| `epsilon` | `0.2` | share of probability spread over the models that aren't the current best, in [0, 1] |
| `auto_decay` | `0.95` | factor applied to past rewards after each update, in (0, 1], so recent results weigh more; `null` to keep all of them equally |
| `shift_by_baseline` | `true` | subtract the initial program's score from rewards |
| `shift_by_parent` | `true` | subtract the parent's score from rewards (the larger of the two baselines is used when both are on) |
| `adaptive_scale` | `true` | rescale the mean rewards to the observed range before adding the bonus |
| `asymmetric_scaling` | `true` | count only improvements (negative rewards become 0); needs one of the shifts |
| `exponential_base` | `1.0` | accumulate rewards as `exp(base × reward) − 1` (in log space), which favors large improvements; `null` for plain sums |
| `seed` | `None` | seed of the bandit's random numbers |

### `async_llm_client_config`

| Type | Default | In `configs/` |
|---|---|---|
| `AsyncClientConfig \| None` | `None` (refused by `TunaEvolutionRunner`) | `max_parallel_queries: [4, 4]`, `min_seconds_between_api_requests: [10, 1]` |

The concurrency and rate limits of the queries to each model of `llm_models`,
one entry per model in each list. Required by `TunaEvolutionRunner`. See
[async-client-config.md](./async-client-config.md).

## Prompt content

### `use_text_feedback`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `true` in `linear_codes_tk` |

Whether the `text_feedback` the evaluator returns is shown to the model: the
parent's feedback in the prompt, and the feedback of the inspirations with
their code. The meta-recommendations also read it. Turn it on when the
evaluator explains why a program scored as it did. It makes the prompts
longer, which affects `max_length` and `max_model_len`.

## Meta-recommendations

Every `meta_rec_interval` evaluated programs, a *meta* model reads the
recently evaluated programs and writes a summary and a short list of
recommendations. These are added to the system message of the following
generations, under "Potential Recommendations". They are off unless both
`meta_rec_interval` and `meta_llm_models` are set.

### `meta_rec_interval`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| None` | `None` | `10` (`medium_budget`, `large_budget`) |

The number of evaluated programs between two updates of the
recommendations. This counts **programs, not generations**: with 8 branches
per generation, `10` updates them about every 1.25 generations. A final
summary is written at the end of a run that completes.

An update blocks the runner while the meta model answers: no job is
processed in the meantime.

With training, the recommendations are part of the system message, so the
prompts of generations before and after an update differ. Pairs are only
made within a generation, so this doesn't mix prompts.

### `meta_llm_models`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str] \| None` | `None` | `["gpt-6.2-sol"]` (`medium_budget`, `large_budget`) |

The models that write the recommendations, with the same names as
`llm_models`. They are queried through ShinkaEvolve's synchronous client,
without `AsyncClientConfig`. An API model is the usual choice. A `local-`
model is only reachable while the vLLM server runs, and with training it
must be the trained model.

### `meta_llm_kwargs`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | `temperatures: [0.0]` |

Sampling parameters of the meta models, with the same keys as `llm_kwargs`.
The keys of its `model_kwargs` are models of `meta_llm_models`.

### `meta_max_recommendations`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `5` | not set |

The number of recommendations the meta model is asked for. More
recommendations make the system message longer.

## Embeddings and novelty

### `embedding_model`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | `gemini-embedding-001` (`tuna_small_budget`); `text-embedding-3-small` (others) |

The model that embeds each program's code (the evolve block only) for the
novelty check. The database also uses the embeddings to place the programs on
the 2D and 3D maps of the web UI. Supported names are in
[`shinka/llm/embedding.py`](../../../../shinka/llm/embedding.py): OpenAI
(`text-embedding-3-small`, ...), Azure (`azure-<name>`) and Gemini
(`gemini-embedding-001`, ...). Each needs its key. Embedding costs count
toward `max_api_cost`.

With `null`, no program is embedded and the novelty check is skipped. The
database still creates an OpenAI client for `text-embedding-3-small`, so
`OPENAI_API_KEY` must be set: without it, the OpenAI library refuses to
create the client ("Missing credentials") and the run fails at start-up.

`db_config.embedding_model` has no effect: this is the setting that counts.

### `code_embed_sim_threshold`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `1.0` | not set |

The novelty check. A new patch whose embedding has a cosine similarity above
this value with a program of the parent's island counts as too similar. The
novelty model then decides, if there is one; without one, the patch is
rejected. A rejected patch is regenerated from the same prompt, up to
`max_novelty_attempts` times.

With the default `1.0`, nothing is ever above the threshold, so the check is
effectively off. Values around `0.95` to `0.99` reject near-copies. The check
only runs once every island has a correct program, and only with an
`embedding_model`.

### `max_novelty_attempts`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `3` | not set |

How many patches a branch may generate while its patches are rejected as too
similar. Each attempt is a new conversation from the original prompt, with
up to `max_patch_attempts` tries. If the last one is rejected too, its
program is evaluated anyway: in TunaEvolve, the novelty check changes which
reply a branch keeps, never the number of programs.

Only the last attempt's conversation is stored, so only it can become
training data.

### `novelty_llm_models`

| Type | Default | In `configs/` |
|---|---|---|
| `list[str] \| None` | `None` | not set |

The models that judge whether a patch above the similarity threshold is
novel after all. Each one compares the patch with the most similar program
of the island. Without them, a patch above the threshold is always rejected.
Each judgment counts toward `max_api_cost`. A patch can be judged up to
`max_novelty_attempts` times per attempt, so up to `max_novelty_attempts²`
judgments per branch.

### `novelty_llm_kwargs`

| Type | Default | In `configs/` |
|---|---|---|
| `dict` | `{}` | not set |

Sampling parameters of the novelty models, with the same keys as
`llm_kwargs`. The keys of its `model_kwargs` are models of
`novelty_llm_models`.

### `novelty_async_llm_client_config`

| Type | Default | In `configs/` |
|---|---|---|
| `AsyncClientConfig \| None` | `None` | not set |

Concurrency and rate limits of the novelty models, one entry per model of
`novelty_llm_models`. Required when `novelty_llm_models` is set. See
[async-client-config.md](./async-client-config.md).

## Run safety

Added by TunaEvolve, all off by default, and only applied by `main.py`:
`shinka_launch` warns that it ignores them. They are declared in
`configs/tuna_config.yaml` so that they can be set from the command line,
e.g. `evo_config.max_api_cost=20`.

### `max_api_cost`

| Type | Default | In `configs/` |
|---|---|---|
| `float \| None` | `None` | `null` |

A cap on the estimated cost of the run, in USD (the unit of the pricing
table), summing patch queries, embeddings, novelty judgments and
meta-recommendations. Once it is reached, no new generation starts. The
generations already started finish, so the final cost can go a little past
the cap. The run then writes `budget_stop.json` to `results_dir` (the
reason, the generations completed, and the costs by kind) and neither trains
nor starts another evolution period.

The cost is rebuilt from the database when a run is resumed, so restarting
doesn't reset it. Costs are estimates from token counts and the pricing
table: keep a margin below the real budget. Local models cost nothing. It
must be positive.

### `max_failed_generations`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| None` | `None` | `null` |

A circuit breaker: stop after this many completed generations in a row
without a correct program. That usually means a wrong key, an unreachable
model or a broken evaluator. It is checked, like the cost cap, before each
new generation starts. The run then writes `breaker_stop.json`. Only the
generations completed by the current process count, so a restart after a
fix starts a new count. It must be at least 1.

Set it above the number of generations a hard task can go without a correct
program.

### `run_fingerprint`

| Type | Default | In `configs/` |
|---|---|---|
| `dict \| None` | `None` | set by each task |

What defines the scores of the task: the objective, its constants, and the
evaluation budget. It is declared by the task, not chosen for a run. A new
run stamps it into its database. A resumed run compares it with the stamp
and refuses to start if they differ, since its old and new scores wouldn't be
comparable. The error lists the keys that differ.

```yaml
run_fingerprint:
  task: "linear_codes"
  objective: "softlex: maximize -log_B(1 + sum_{w=1}^{T} A_w * B^(T - w)), B = 2^k"
  n: 50
  k: 12
  T: 18
  run_timeout_seconds: ${evaluate_function.run_timeout_seconds}
  evaluation_time_limit: ${oc.select:job_config.time,null}
```

- Values must be JSON (strings, numbers, booleans, `null`, lists, mappings).
  Interpolations are resolved before the comparison.
- Constants that live in the task's Python files must be kept in step by
  hand. Interpolate the ones that are arguments of `evaluate_function`.
- A database without a stamp (made before stamps existed) is stamped with the
  current fingerprint, or `null` if the task declares none. A resumed run
  that declares no fingerprint, when the database has one, is refused.

### `allow_fingerprint_mismatch`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | `false` |

Resume a run whose `run_fingerprint` differs from its database's. A warning
lists the differences, and the database is stamped with the new fingerprint.
Use it when the change doesn't affect the scores, e.g. a fingerprint key that
was added or renamed.

## Records

Each launch of a run, first or resumed, by `main.py` or `shinka_launch`,
appends a line to `run_launches.jsonl` in `results_dir` and writes
`launches/<NNN>/`: the resolved configuration, the version of the code (the
commit and the uncommitted changes), the packages installed, and the first
generation the launch runs. See "The output folder" in
[overview.md](../../overview.md#the-output-folder).

### `copy_source_code`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `False` | not set |

Also copy the code to `launches/<NNN>/code/` at each launch: `shinka/`,
`configs/`, `main.py`, `pyproject.toml`, `uv.lock`, `.python-version` and
the task's folders, about 6 MB. Set it when the repository may be deleted or
rewritten before the results are analysed: without the copy, the code is
rebuilt from the commit and the saved changes. Without git, the code is
always copied.

## Checked at start-up

- `max_api_cost` must be positive and `max_failed_generations` at least 1
  (`EvolutionConfig`).
- `run_fingerprint` must be a mapping of JSON values (`EvolutionConfig`).
- `patch_type_probs` must sum to 1 (`PromptSampler`).
- `language` must be supported, `async_llm_client_config` must be set, and so
  must `novelty_async_llm_client_config` if `novelty_llm_models` is; each list
  of an `AsyncClientConfig` must have one entry per model
  (`TunaEvolutionRunner`).
- `llm_dynamic_selection` must be `null`, `ucb`, `ucb1` or a `BanditBase`.
- The `local-` models must fit the vLLM server: one model, the trained one
  with training (`main.py`, before the runner is built).
- A resumed run's `run_fingerprint` must match its database's, unless
  `allow_fingerprint_mismatch` is set.

## See also

- [async-client-config.md](./async-client-config.md): per-model concurrency
  and rate limits.
- [database/database-config.md](../database/database-config.md): how the
  parent and inspirations of a generation are chosen.
- [training/evotune-config.md](../training/evotune-config.md): how the
  programs of a generation become preference pairs.
- [task.md](../task.md): the keys a task sets.
