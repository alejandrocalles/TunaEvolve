# Creating a new task (guide for Claude)

This file is written for Claude, and is usually reached from step 2 of
[configure.md](./configure.md). Help the user turn their problem into a task
that TunaEvolve can evolve, then go back to configure.md and continue with
step 3. Follow the same interview rules as configure.md: one topic at a time,
recommend before asking, plain language.

Only Python tasks evaluated locally are covered here. These steps follow the
task-writing guidelines in [overview.md](./overview.md#guidelines-for-writing-tasks).
Every key of a task file is described in [configuration/task.md](./configuration/task.md).

## What a task is

Three files, where `<name>` is a short snake_case name:

| File | Purpose |
|---|---|
| `examples/<name>/initial.py` | The starting program. Only the code between the `EVOLVE-BLOCK` markers is changed by the LLM. |
| `examples/<name>/evaluate.py` | Runs a program and scores it. |
| `configs/task/<name>.yaml` | Connects the two and describes the task to the LLM. |

`examples/circle_packing/` and `tests/component/fixtures/tasks/spread_points/`
are good references; read them before writing the files.

## Step 1: Understand the problem

Ask, in plain language:

- **What should get better?** This becomes the score, a single number where
  **higher is better**. If the user wants something smaller (an error, a
  time), use its negative.
- **What makes an answer invalid?** These become the validation checks (wrong
  shape, constraint violated, ...).
- **Is there a simple starting solution?** If not, propose a naive one.
- **How long can one evaluation take?** Aim for seconds. Every generation
  evaluates several programs, so slow evaluation makes the run slow.
- **Which libraries may the solution use?** Suggest a short list that fits
  the problem (e.g. `math`, `itertools`, `numpy`, parts of `scipy`). Patches
  that use anything else fail, so this list must be fixed now.

Check that the score can improve step by step. TunaEvolve trains the model
on pairs of programs with different scores, so a score that is almost always
0 or 1 gives it nothing to learn from. If the user's score is pass/fail,
suggest a graded version (e.g. the fraction of test cases passed).

## Step 2: Write `initial.py`

- Import **everything the evolved code may use** at the top of the file,
  outside the markers, including libraries the initial code doesn't use yet.
  Code outside the block is never evolved, and a library that isn't imported
  there may be missing from the evaluation environment. Install any that are
  missing with `uv add <package>`.
- Put the code the LLM may change between `# EVOLVE-BLOCK-START` and
  `# EVOLVE-BLOCK-END`. Keep the entry point outside the markers too, so it
  can't be broken.
- Outside the block, define an entry point (e.g. `run_experiment(seed)`) that
  calls the evolved code and returns its result. The evaluator calls it.
- Docstrings and comments inside the block help the LLM understand the goal.

```python
# Everything the evolved code may use; the task message forbids other imports.
import math

import numpy as np
from scipy import optimize

# EVOLVE-BLOCK-START
def solve(rng: np.random.Generator) -> np.ndarray:
    """Naive baseline: ..."""
    ...
# EVOLVE-BLOCK-END


def run_experiment(seed: int = 0) -> np.ndarray:
    return solve(np.random.default_rng(seed))
```

## Step 3: Write `evaluate.py`

Use `run_shinka_eval` from `shinka.core`. It loads the program, calls the entry
point `num_runs` times, catches crashes, and writes `correct.json` and
`metrics.json` in `results_dir`. Provide:

- `validate_fn(result) -> (is_valid, error_message)`: the error message is
  shown to the LLM, so make it specific.
- `aggregate_metrics_fn(results) -> dict` with:
  - `combined_score` (required): the score to maximize, a finite number of
    any range (negative scores are fine). Don't invent a score for a failed
    run (such as 0): an invalid program gets no score. The library ignores
    the score of a program that failed validation, and a program reported as
    correct without a finite score is treated as invalid;
  - `public` (optional): extra numbers shown to the LLM;
  - `private` (optional): extra numbers that are saved but not shown;
  - `text_feedback` (optional): a string shown to the LLM, used only when
    `evo_config.use_text_feedback: true`.
- `main(program_path, results_dir)`: the function the task config points to.
  Keep an `argparse` block as well so the file can be run on its own.

```python
import argparse
from shinka.core import run_shinka_eval

def validate(result):
    ...
    return True, None

def aggregate(results):
    score = ...
    return {"combined_score": score, "public": {...}, "private": {}}

def main(program_path: str, results_dir: str):
    run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_experiment",
        num_runs=1,
        get_experiment_kwargs=lambda i: {"seed": i},
        validate_fn=validate,
        aggregate_metrics_fn=aggregate,
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", default="initial.py")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
```

Things to know:

- During a run, the evaluator runs with `examples/<name>/` as the working
  directory, so data files next to it can be opened with relative paths.
- There is no time limit on local evaluations unless `job_config.time` is
  set. If evolved programs could hang (loops, search), pass
  `run_timeout_seconds` to `run_shinka_eval`: each run is then made in a
  process of its own, stopped after that time, and the program can't change
  the evaluator's code.

## Step 4: Write `configs/task/<name>.yaml`

```yaml
evaluate_function:
  _target_: examples.<name>.evaluate.main
  program_path: ???
  results_dir: ???

distributed_job_config:
  eval_program_path: "shinka/eval_hydra.py"

evo_config:
  task_sys_msg: |
    <the task description, see below>
  language: "python"
  init_program_path: "examples/<name>/initial.py"
  run_fingerprint:
    task: "<name>"
    objective: "<what is maximized>"
    # the constants the score depends on, e.g. n: 50
    evaluation_time_limit: ${oc.select:job_config.time,null}

exp_name: "tuna_<name>"
```

`run_fingerprint` lists whatever defines the task's scores: the objective,
its constants and the evaluation budget. It is stamped into the run's
database, and a run is not resumed under a different one, since its scores
would not be comparable (see [configure.md](./configure.md)). Constants that
are arguments of `evaluate_function` can be interpolated, e.g.
`n: ${evaluate_function.length}`, as in
[configs/task/linear\_codes\_tk.yaml](../../configs/task/linear_codes_tk.yaml).
Constants written in `initial.py` or `evaluate.py` must be kept in step by
hand. Include the time limits too (`run_timeout_seconds`, a budget per run),
since a program stopped sooner scores differently.

Write `task_sys_msg` with the user. It should say:

- the role ("You are an expert in ...");
- what the evolved function does and what the score measures;
- the constraints: signature, return type, time limit;
- the imports that are available (the same list as in `initial.py`) and that
  no other import is allowed;
- the best known value, if there is one;
- any hints the user has about promising approaches.

For example, the end of the `spread_points` message:

```text
The program already imports everything you may use: the standard modules
itertools and math, numpy (as np), and scipy's optimize and spatial modules.
Don't add any other import.
```

## Step 5: Test

Run these yourself and fix any problem before going back to configure.md:

1. **The evaluator on the initial program:**
   `uv run python examples/<name>/evaluate.py --program_path examples/<name>/initial.py --results_dir <scratch dir>`.
   Check that `correct.json` says `true` and that `metrics.json` has a sensible
   `combined_score`. Show the user the baseline score.
2. **The imports match:** every library imported in `initial.py` is listed in
   `task_sys_msg`, and the other way round.
3. **A broken program is rejected:** copy `initial.py`, break the result
   (e.g. wrong shape), and check that `correct.json` says `false` with a
   helpful error. In a run, the error is stored with the program
   (`metadata["evaluation"]`) and shown in the web UI.
4. **The config resolves:**
   `uv run main.py task@_global_=<name> --cfg job` prints the configuration
   without running anything.

If the task needs to check something at launch, build its system message from
code, or act on each evaluated program, see the optional
[task hooks](./configuration/task.md#hooks).

Then return to step 3 of [configure.md](./configure.md), and use
`override /task@_global_: <name>` in the variant file.
