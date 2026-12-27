# Component tests

Scripts that test one component of TunaEvolve end to end with **real models**:
real API calls, real GPUs, real training. They complement the unit tests in
`tests/test_*.py` (run by pytest, no models needed). Pytest does not collect
these scripts, since their names don't start with `test_`.

Run them from the repository root with `uv run`:

| Script | What it tests | Requirements |
|---|---|---|
| `patch_generation.py` | Evolution only: prompts, LLM queries, retries, patch parsing and evaluation, on a toy task | API key of the model, or a GPU for a `local-` model (served with vLLM) |
| `dpo_training.py` | DPO training: dataset from synthetic programs, `run_dpo_training` over one or more periods (in one process, or with DDP/FSDP over several GPUs), saved models, optionally vLLM serving | GPU(s), access to the model weights |
| `vllm_serving.py` | vLLM serving only: `VLLMServer` startup, `/v1/models`, a query through the runner's client, shutdown. Streams the server's logs into the test log | GPU, access to the model weights, port 8000 free |
| `tuna_evolve.py` | The full `TunaEvolveLauncher` loop: vLLM serving + evolution + DPO training periods | GPU(s), access to the model weights |

```bash
uv run tests/component/patch_generation.py --model gpt-5.6
uv run tests/component/patch_generation.py --model local-google/gemma-3-4b-it
uv run tests/component/dpo_training.py --model google/gemma-3-4b-it --periods 2 --serve
uv run tests/component/dpo_training.py --model google/gemma-3-4b-it --distributed ddp --periods 2
uv run tests/component/vllm_serving.py --model google/gemma-3-4b-it
uv run tests/component/tuna_evolve.py --model google/gemma-3-4b-it
```

Each script has a `--help` describing its options.

## Configuration

The scripts build every configuration object in Python (`EvolutionConfig`,
`DatabaseConfig`, `DPOTrainingConfig`, `VLLMConfig`, ...), with small,
test-sized values, and don't use Hydra or the YAML files in `configs/`: they
test the components, not the way they are configured. Each script is
self-contained: everything it needs is in the script, apart from the data in
`fixtures/`.

Secrets (API keys, `HF_TOKEN` for gated models) are read from the
environment. Each script loads the repository's `.env` at startup, before
anything uses them, so subprocesses such as the vLLM server inherit them too.
Variables already set in the shell take precedence over `.env` at that point.

The main settings are command line options, for example:

```bash
uv run tests/component/patch_generation.py --model gpt-5.6 \
    --generations 5 --patch-types full --max-tokens 32768 --reasoning-effort medium
uv run tests/component/dpo_training.py --model google/gemma-3-4b-it --no-lora --precision fp32
uv run tests/component/tuna_evolve.py --model google/gemma-3-4b-it --generations 8 --generations-per-period 3
```

To change a setting without an option, edit the config objects in the script.

## Results

- Exit code: `0` all checks passed, `1` a check failed or the script
  crashed, `77` skipped (missing API key or GPU).
- Every run writes to `outputs/<script>/<timestamp>/` (ignored by git):
  `summary.txt` (the checks), `component_test.log`, `args.json` (the
  options), and the run's own files: evolution results and database,
  checkpoints, vLLM logs (`vllm.out` and `vllm.err` under `vllm_logs/`, in a
  folder per period for `tuna_evolve.py`; only
  `vllm_serving.py` also copies them into the test log), and `report.json`
  for patch generation.
- Checkpoints are full models (several GB each). To save them elsewhere,
  e.g. on a larger disk, pass `--dpo-checkpoints <root>` to `dpo_training.py`
  or `tuna_evolve.py`: they go to `<root>/<script>_<timestamp>_<model>/`
  (e.g. `tuna_evolve_20261215_011826_google--gemma-3-12b-it`), with the same
  timestamp as the run's output folder.
- To debug a model that doesn't serve (e.g. after `dpo_training.py --serve`
  fails), run `vllm_serving.py --model <path to the saved model>`.
- Thresholds of `patch_generation.py` can be adjusted, e.g.
  `--min-valid-fraction`, `--min-first-reply-fraction`, `--allow-incomplete`.

## Layout

```
tests/component/
├── README.md
├── patch_generation.py
├── dpo_training.py
├── vllm_serving.py
├── tuna_evolve.py
├── fixtures/
│   ├── tasks/<task>/      # toy tasks for evolution
│   │   ├── task.yaml      #   language, file names and task system message
│   │   ├── initial.py     #   initial program with an EVOLVE-BLOCK
│   │   └── evaluate.py    #   evaluator, run as `python evaluate.py --program_path ... --results_dir ...`
│   └── preferences/<name>.yaml   # synthetic evolution histories for DPO
└── outputs/               # results of the runs (ignored by git)
```

### Toy tasks

A toy task should evaluate in seconds, have a score that a model can improve
step by step (so that DPO gets pairs with different scores), and be hard to
"solve" with a constant answer. `spread_points` places 12 points in the unit
square to maximize their minimum distance: the random baseline scores about
0.04, a grid about 0.33, the best known layout about 0.389.

To add a task, create `fixtures/tasks/<name>/` with the three files above and
pass `--task <name>`. The model sees the whole initial program, once per
program in each prompt: keep notes for developers in `task.yaml` rather than in
its comments, don't call the task a toy in it, and don't describe the
implementation in docstrings inside the EVOLVE-BLOCK (models copy them
unchanged into programs that do something else).

### Synthetic preference data

`fixtures/preferences/<name>.yaml` describes an evolution history: per
generation, the shared user prompt and, per branch, the model's replies, the
status of the first reply, correctness and score. `load_preference_programs()` in `dpo_training.py`
turns it into `database.Program` objects whose metadata has exactly the format
the runner stores (`llm_result.new_msg_history`, `llm_result.system_msg`,
`first_reply_status`), so `build_dpo_dataset` is tested on realistic input
without running evolution. YAML keeps multi-line code readable and easy to
review in diffs. Cover the cases the dataset logic distinguishes: several
correct scores, incorrect programs, and invalid first replies followed by
retries.
