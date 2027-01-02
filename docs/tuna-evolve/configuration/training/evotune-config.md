# `EvoTuneConfig`

The EvoTune algorithm itself: whether the model is trained, how many
generations separate two training periods, and which programs and pairs make
up the preference dataset.

| | |
|---|---|
| Class | `shinka.train.configuration.EvoTuneConfig` ([`shinka/train/configuration.py`](../../../../shinka/train/configuration.py)) |
| YAML key | `training_config.evotune` |
| Set in | [`configs/training/dpo.yaml`](../../../../configs/training/dpo.yaml) |
| Read by | `TunaEvolveLauncher` ([`shinka/train/launcher.py`](../../../../shinka/train/launcher.py)), `build_dpo_dataset` ([`shinka/train/dataset.py`](../../../../shinka/train/dataset.py)); `main.py` (`training_enabled`) |
| Origin | TunaEvolve |

```yaml
training_config:
  evotune:
    _target_: shinka.train.configuration.EvoTuneConfig
    training_enabled: true
    num_generations_per_period: 2
    dataset_window: null
    percentile_threshold_for_chosen_program: null
```

## How preference pairs are built

At each training period, the dataset is rebuilt from the programs in the
database, one generation at a time. Pairs are only made **within a
generation**, because the branches of a generation answer the same prompt
(see [evolution-config.md](../evolution/evolution-config.md#how-a-generation-runs)).
A DPO pair is a prompt with a *chosen* and a *rejected* reply.

For each program, only the **first reply to the original prompt** is used:

- if it was a valid patch, it is the program's sample: chosen or rejected,
  depending on the program's evaluation;
- if it wasn't (the patch failed and was retried with feedback), this first
  reply can only be a rejected sample. The program's final reply, which
  answers the feedback rather than the prompt, is never used.

Then, in each generation:

1. The samples of **correct** programs are grouped by score. Their scores are
   sorted and split into a lower half and an upper half. The lowest score of
   the lower half is paired with the lowest of the upper half, the second
   with the second, and so on. Each pair takes a random sample of each score.
   *k* distinct scores give ⌊*k*/2⌋ pairs.
2. Each **rejected** sample (an incorrect program, or a failed first reply)
   is paired with a correct sample, cycling through them.

A generation without a correct program gives no pair. Pairs come from every
model of `evo_config.llm_models`, API models included. The random choices
are made again at each period, so the same generation can give slightly
different pairs from one period to the next.

Replies that were never stored give no sample: empty replies, replies cut off
by the output limit, and failed queries. A generation's prompt depends on its
parent and inspirations. As programs grow, so do prompts, which
`hyperparameters.max_length` may then cut (see
[dpo-hyperparameters.md](./dpo-hyperparameters.md#max_length)).

## Parameters

### `training_enabled`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | `true` |

Train the model between evolution periods. With `false`, the run is plain
evolution with the models of `evo_config.llm_models`, for all
`evo_config.num_generations` at once:

- `training_config.model_id` and the other training settings are ignored;
- vLLM is started only if a `local-` model is used (at most one), and kept
  running for the whole run;
- without a `local-` model, no GPU is needed, and the CUDA check at launch is
  skipped;
- the run can be resumed (see [run.md](../run.md#run_name)).

A run with `false` is the baseline for measuring what training adds: same
models, same budget, no training.

### `num_generations_per_period`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `3` | `2` |

The number of generations in each evolution period, between two training
periods. The first period starts after generation 0, so with `2` the
periods are generations 1–2, 3–4, and so on, with a training period after
each except the last.

- **Shorter periods** update the model more often, on datasets that grow by
  fewer pairs each time. Each period also costs a vLLM restart (model
  loading, CUDA graphs) and the training's set-up, which can take minutes for
  large models.
- **Longer periods** give each training more new data, and the model changes
  less often.
- The number of pairs a period adds is about
  `num_generations_per_period × num_branches_per_generation`.

The `period_timings.jsonl` file in `training_config.log_dir` shows how long
each phase takes. Use it to balance the two.

### `dataset_window`

| Type | Default | In `configs/` |
|---|---|---|
| `int \| None` | `None` | `null` |

If set, a positive integer: only the programs of the last `dataset_window`
generations are used, counted back from the latest generation in the
database. With `null`, every generation of the run is used, at every period.

With `null`, the dataset grows with the run. Each period trains again on all
the earlier pairs, for `hyperparameters.epochs` epochs, so early generations
are trained on many times and training gets slower as the run goes on. A
window keeps the dataset, and the time per period, bounded, and focuses
training on recent prompts, which resemble the ones the model will answer
next. A window of `num_generations_per_period` trains each pair in a single
period.

With `num_generations_per_period: 2` and `dataset_window: 4`, the training
after generation 6 uses generations 3 to 6.

### `percentile_threshold_for_chosen_program`

| Type | Default | In `configs/` |
|---|---|---|
| `float \| None` | `None` | `null` |

If set, a number in [0, 1]: drop the pairs whose chosen program scores below
this percentile of the scores of the correct programs used for the dataset
(those of the window, with `dataset_window`). Incorrect programs don't count:
they have no score. The percentile is computed with linear interpolation.

This trains the model only toward the better programs of the run. With
`0.5`, a pair whose chosen program is below the median is dropped, even if
its rejected program was worse. Pairs of the early generations, whose scores
are low, tend to be dropped as the run improves. High values leave few
pairs. If none is left, the run stops, as when no pair can be built.

## What stops training

- **No pair can be built** (no generation has a correct program, or the
  percentile threshold leaves none): the run stops with an error after the
  evolution period, without training.
- **Every pair is longer than `max_length`**, with `drop_long_pairs`: the
  run stops in the same way.
- **A safeguard stops evolution** (`max_api_cost`, `max_failed_generations`):
  no further training or evolution period.

## Checked at start-up

- `dataset_window` must be a positive integer or `null`.
- `percentile_threshold_for_chosen_program` must be a number in [0, 1] or
  `null`.

## See also

- [dpo-training-config.md](./dpo-training-config.md): the periods and their
  outputs.
- [dpo-hyperparameters.md](./dpo-hyperparameters.md): how the pairs are
  trained on.
- [evolution-config.md](../evolution/evolution-config.md#num_branches_per_generation):
  the number of replies per prompt.
