# Agent design

Evolve an *agent scaffold*: the Python code around an LLM that decides how to
prompt it, how many times, and how to combine its answers. The scaffold is
scored on competition math problems.

This is the agent design task of ShinkaEvolve, in the spirit of ADAS
(Automated Design of Agentic Systems). It used to live in
`examples/adas_aime/`.

## The AIME

The problems come from the **AIME** (American Invitational Mathematics
Examination), the second round of the US high-school math olympiad selection,
after the AMC. Each year has two papers of 15 problems, so 30 problems a year.
Every answer is an integer from 0 to 999, which makes grading exact: no proofs,
no partial credit. The problems are hard for small models, so the score leaves
room to improve.

`AIME_Dataset_1983_2025.csv` holds the problems and answers from 1983 to 2025
(one row per problem: `Year`, `Problem Number`, `problem`, `answer`, ...). An
evaluation uses the problems of one year (`year`). The file has 30 for
every recent year except 2023, which has 29.

## How a program is scored

The evolved code is the `Agent` class in `initial.py`, between the
`EVOLVE-BLOCK` markers. `evaluate.py` runs it `num_experiment_runs` times on
every problem of the year, in parallel (one thread per CPU, at most 30). The
agent's `forward(problem)` may query the model (`model_name`) at most
`max_calls` times per problem, and must end its reply with the answer in a
LaTeX `\boxed{...}`.

- `combined_score`: the mean accuracy over the runs, in percent.
- Public metrics: `cost` (the mean API cost of a run, in USD) and
  `avg_num_llm_calls` (queries per problem).
- Text feedback: one problem that the agent got wrong in every run, with its
  reply, its answer and the right answer.

**Each evaluation costs API credits**: with the defaults, 3 runs × 30
problems × up to 10 queries to `gpt-5.6-luna`. It needs `OPENAI_API_KEY`. The
models the agent can use are those priced in `costs_per_token` in
`utils.py`.

## Files

| File | What it is |
|---|---|
| `initial.py` | the initial scaffold: one query per problem |
| `evaluate.py` | the evaluator (`main(program_path, results_dir, model_name, year, num_experiment_runs, max_calls)`) |
| `math_eval.py` | runs an agent on one year's problems and grades the answers |
| `utils.py` | the LLM client, the call limit, and answer normalization |
| `AIME_Dataset_1983_2025.csv` | the problems and answers |
| `run_evo.py` | a run with ShinkaEvolve's Python API (run it from this folder) |
| `discovered/` | two scaffolds found by earlier runs |

## Running it

The task file is [`configs/task/agent_design.yaml`](../../configs/task/agent_design.yaml),
where the evaluator's arguments are set. See
[task.md](../../docs/tuna-evolve/configuration/task.md).

```bash
# One evaluation of the initial program (costs API credits). Run it from this
# folder: the dataset is read relative to the working directory.
cd examples/agent_design
uv run python evaluate.py --program_path initial.py --results_dir /tmp/agent_design_eval
cd ../..

# Evolution with ShinkaEvolve's launcher and the example variant
uv run shinka_launch variant=agent_design_example
```

For a TunaEvolve run (`main.py`), write a variant that selects
`task@_global_: agent_design` with `evolution@_global_: tuna_small_budget` (see
[config-files.md](../../docs/tuna-evolve/configuration/config-files.md#making-your-own-configuration)),
or ask Claude to walk you through [configure.md](../../docs/tuna-evolve/configure.md).
