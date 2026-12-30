# Toolkit task: binary linear codes

The LLM evolves `search(n, k, budget, rng, tk)`, which returns a (k, n) 0/1
generator matrix of a binary linear [n, k] code with the largest minimum
distance it can find. `tk` is a toolkit of classical building blocks: choosing
and combining them is the evolved program's job, and the toolkit has no recipe
for any particular [n, k].

The toolkit (`lc_*.py`, `fast_weight.py`, `test_toolkit.py`) was written by
[Aseddas](https://github.com/Aseddas) and adapted to this repository. Its
weight enumerator, originally in C, was ported to numba.

## Running

- A run with a frontier model only: `uv run shinka_launch variant=linear_codes_tk_example`.
- A run that also trains a local model with DPO (needs a GPU):
  `uv run main.py variant@_global_=tuna_linear_codes_tk_example`.
- The task is set in [configs/task/linear\_codes\_tk.yaml](../../configs/task/linear_codes_tk.yaml):
  n, k, the objective's cap, the budget and the number of seeds.
- The starting program alone, from the repository root:
  `uv run python -m examples.linear_codes_tk.evaluate --results_dir <dir> --budget_seconds 20`.
- The toolkit's checks, from this folder: `uv run python test_toolkit.py`.
- The toolkit part of the system message, from this folder: `uv run python lc_toolkit.py`.

## Files

| File | Role |
|---|---|
| `lc_core.py` | `Cand`, `Budget`, GF(2) linear algebra, constants |
| `lc_score.py`, `fast_weight.py` | the exact scorer: (d, A_d), weight distributions and weight vectors, from a Gray-code enumeration compiled with numba (k <= 26) |
| `lc_algebra.py` | GF(2)[x] arithmetic, factoring of x^m+1, GF(2^s) arithmetic, `subfield_subcode`, `concatenate` |
| `lc_engine.py` | exact column annealing (k <= 24), `select_columns`, `param_search`, `best_column` |
| `lc_ops.py` | operators: subcode, supercode, add columns, Construction X, (u\|u+v), `derive`; symmetry: `orbit_span`, `shift_perm`, `permute_columns` |
| `lc_families.py` | seed families: quasi-cyclic (one or several generators), cyclic parents, concatenated, Goppa |
| `lc_runtime.py` | `run_lanes` (time-sliced lanes that survive crashes, with exact scoring) and the telemetry shown to the model |
| `lc_toolkit.py` | the facade `tk.*` (57 exports, grouped) and the toolkit part of the system message |
| `initial.py` | the starting program: races the seed families with `run_lanes`, then polishes the best codes of the two best families |
| `evaluate.py`, `run_seed.py` | the evaluator, and what it runs in each seed's process |
| `task.py` | the task's hooks: `build_task_msg` (`task_msg_builder`) and `validate_launch` (`launch_validation_hook`) |
| `test_toolkit.py` | 86 checks against codes with known answers (Golay, Hamming, BCH, Reed-Muller, ...), of the primitives and of `run_lanes` |

Each `lc_*` module imports only from the ones above it in this table. They
import each other by bare name, so the evaluator and `task.py` put this folder
on `sys.path`.

## What the evaluator does

- **Median over seeds.** `run_search` is run once per seed (`eval_seeds`, one
  after another, each with the full `budget_seconds`), and the program's score
  is the median of the seeds' scores: a program that finds a good code on one
  seed in three scores like one that never does. One evaluation takes about
  `eval_seeds × budget_seconds`.
- **One process per seed.** Each seed runs in a process of its own
  (`run_seed.py`, through `shinka.isolated_run`), which only sends back the
  matrix, its run time and the lanes' telemetry. The program is never loaded
  in the evaluator's process, so it can't change how it's scored, e.g. by
  replacing `tk.spectrum`. A seed's process is stopped after
  `1.1 × budget + 3 s`, plus 30 s for its start-up.
- **Exact scores only.** Every returned matrix is checked (shape, integer 0/1
  entries, rank) and scored with the softlex objective of
  [examples/linear\_codes/objective.py](../linear_codes/objective.py), from the
  weight distribution computed by the evaluator. An invalid matrix, an
  exception, or a search that runs longer than `1.1 × budget + 3 s` leaves the
  program without a score. An exception is reported with the last frames of
  its traceback.
- **Feedback** (`use_text_feedback`): the score and its formula, d and A_d of
  every seed, the structure of the median seed's code (`tk.profile`), the
  Griesmer bound, and for every seed one entry per lane reported through
  `tk.run_lanes` or `tk.note`.
- **Best code kept.** The public metrics and `extra.npz` describe the best
  seed's code, so a code found on one seed only isn't lost. The
  post-evaluation hook saves the codes that reach `best_known_distance`.

## The weight enumerator

`fast_weight.py` enumerates the 2^k codewords in Gray-code order, in functions
compiled with numba on first use (about 5 s) and cached in `__pycache__` for
the CPU they were compiled on (about 0.25 s to load). The launch validation
compiles them, which fills the cache for evaluation nodes with the same CPU.
It's multithreaded: `evaluate_function.threads` sets the number of threads.
It's slower than the toolkit's original C enumerator: see the
[known issues](../../docs/tuna-evolve/development/issues.md).

## Coverage of the classical constructions

| Construction | Status |
|---|---|
| cyclic, BCH, quadratic-residue codes | yes: `qc_codes(m=n)`, `parent_codes` (+ `extend_parity`) |
| Reed-Muller | indirectly: punctured RM codes are cyclic, so `parent_codes` reaches them |
| quasi-cyclic, one or several generators (`gens`) | yes (double-circulant is the case k = m) |
| concatenated codes, GF(2^s) outer × simplex inner | yes: `concat_codes` (s = 2, 3, 4) |
| binary Goppa codes | random support and polynomial only (`goppa_codes`); any other parity-check matrix via `subfield_subcode` |
| BCH / alternant / subfield-subcode constructions | primitives: `subfield_subcode(H, s)` with `gf_tables`, `gf_eval` |
| codes with a prescribed automorphism group | primitive: `orbit_span(vectors, perms)` (cyclic and quasi-cyclic are special cases) |
| puncture, shorten, extend, lengthen | yes |
| subcode (expurgation), supercode (augmentation) | yes |
| Construction X, (u\|u+v) | yes |
| exact column annealing, search within a family | yes: `column_search`, `param_search` |
| Construction XX, Y1, (a+x\|b+x\|a+b+x), generalized concatenation | no |
| algebraic-geometry codes, quasi-twisted codes over GF(4) | no |
| group-algebra (dihedral, ...) codes | no ready-made family; buildable from `orbit_span` |
| product codes, lexicodes, anticode/Belov-type codes | no |

## Limits

The engines need k <= 24; the exact scorer needs k <= 26. `qc_codes` needs
an odd circulant size m dividing n and a subset of the factors of x^m+1 whose
degrees add up to the right sum; the other families cover the (n, k) where it
returns nothing.
