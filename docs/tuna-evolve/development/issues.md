# Known issues and potential fixes

Issues found while developing TunaEvolve that are not fixed yet, with the
evidence and a proposed fix.

## Prompts repeat the immutable code of every program

**Where:** `construct_eval_history_msg` in `shinka/prompts/prompts_base.py`,
called by `PromptSampler.sample` (`shinka/core/sampler.py`).

**Issue:** the prompt of a generation shows every inspiration program (archive
and top-k) in full, as well as the current program. The code outside the
EVOLVE-BLOCK (module docstring, imports, constants, entry point) is the same in
every program and can't be changed, yet it is repeated once per program.

**Evidence:** in a component test run (`tests/component/tuna_evolve.py`,
`spread_points` task, 4 archive and 2 top-k inspirations), the prompts grew
from 3.2k characters (generations 1-2, one program) to about 12k (generation 6
on, seven programs). Each program carried 670 characters of code outside the
EVOLVE-BLOCK, more than its evolved code (346 characters at generation 0,
about 880 at generation 14). At generation 9, the repeated outside code took
4.7k of the 12k characters, more than the evolved code of the seven programs
together (4.1k).

This matters for training: DPO drops the preference pairs whose prompt alone
has `max_length` tokens or more, and the length of the prompts grows with the
number of inspiration programs rather than with the evolved code.

**Proposed fix:** show the inspiration programs as the code of their
EVOLVE-BLOCK only, under a short note that the rest of the program is the same
as in the current program, which is still shown in full. That would save about
35% of the prompt with seven programs. It may also help diff patches: in the
same run, 10 of the 22 SEARCH blocks that didn't match copied the code after
the EVOLVE-BLOCK (`# EVOLVE-BLOCK-END` and the entry point), which the
programs of the prompt show every time.

**Related, in the same function:** the heading is repeated, without
distinction, when both archive and top-k inspirations are shown
(`construct_eval_history_msg` is called once for each): give each group its
own heading, e.g. "Diverse prior programs" and "Best prior programs".

## The LLM selection bandit rewards failures with negative objectives

**Where:** `AsymmetricUCB` in `shinka/llm/dynamic_sampling.py`: the default
baseline (`BanditBase.__init__`), `_impute_worst_reward` and `update`. Used
when `evo_config.llm_dynamic_selection` is `ucb` (the `medium_budget` and
`large_budget` evolution configs, the circle packing and ALE-Bench examples;
`tuna_small_budget` turns it off).

**Issue:** the bandit assumes scores of 0 or more, as the library did before
failed evaluations stopped getting a score of 0.0. Each reward is the score
minus a baseline (the larger of the parent's score and the initial program's
score), and a failed evaluation (reward `None`) gets a made-up reward from
`_impute_worst_reward`. Two places use 0.0 as a neutral value:

- the baseline starts at 0.0 and stays there if the initial program has no
  score. With a negative objective, every reward is then clamped to 0, so the
  bandit never learns which model is better;
- without exponential scaling (`exponential_base: null`), the imputed reward
  of a failure is 0.0, which is above every score of a negative objective. A
  failure then counts as a large improvement. With
  `asymmetric_scaling: false`, the imputed reward is computed from means that
  are already shifted by the baseline, and the baseline is subtracted again.

**Evidence:** one update per arm, a real improvement from -10 to -9 against a
failed evaluation, with the parent's score at -10:

| Configuration | Improvement | Failure |
|---|---|---|
| default, initial program scored -10 | 1.0 | 0.0 |
| default, initial program failed (baseline 0.0) | 0.0 | 0.0 |
| `exponential_base: null`, initial program scored -10 | 1.0 | 10.0 |
| `asymmetric_scaling: false`, `exponential_base: null`, initial scored -10 | 1.0 | 10.0 |

The default configuration only ranks the two correctly when the initial
program has a score. The other configurations reward the failure ten times
as much as the improvement.

**Proposed fix:** don't use 0.0 as a neutral score. With no baseline yet,
take the first score the bandit sees, or skip the shift until one is known.
Impute the reward of a failure in the shifted space, as the worst shifted
reward (the clamp to 0 under asymmetric scaling already gives that), never as
a raw score of 0.0. Add a test with a negative objective for each
configuration.

## The archive grows past its size with the copies of the initial program

**Where:** `CombinedIslandManager.copy_program_to_islands` in
`shinka/database/islands.py`, and `ProgramDatabase._update_archive` in
`shinka/database/dbase.py`.

**Issue:** the initial program is copied to every other island, and each copy
is put in the archive (`INSERT OR IGNORE`) without checking
`archive_size`, so that every island has an inspiration. Afterwards,
`_update_archive` only swaps one program for another once the archive is
full, so it never shrinks back. If `archive_size` is below `num_islands`, the
archive holds `num_islands` programs for the whole run.

**Evidence:** 29 correct programs, each better than the last, added after the
initial program:

| `num_islands` | `archive_size` | Archive after gen 0 | Archive at the end |
|---|---|---|---|
| 4 | 2 | 4 | 4 |
| 8 | 3 | 8 | 8 |
| 4 | 10 | 4 | 10 |

The copies are replaced as better programs arrive, so only the size is wrong.
It only matters with an archive smaller than the number of islands. Until
they are replaced, the copies are identical programs that can be sampled as
inspirations together when islands are not kept separate.

**Proposed fix:** let `_update_archive` evict the worst programs until the
archive is back within `archive_size`, instead of swapping one for one. Or
reject a configuration where `archive_size < num_islands`, if every island
needs its copy in the archive.

## The toolkit's weight enumerator is slower in numba than in C

**Where:** `examples/linear_codes_tk/fast_weight.py`, used by every exact score
of the toolkit task (`lc_score.py`).

**Issue:** the toolkit's original enumerator was written in C (OpenMP, loaded
with ctypes, compiled on first use with `-march=native`). It was ported to
numba to drop the need for a C compiler on the evaluation nodes, the crash of
a library compiled with `-march=native` on a node with an older CPU, and the
silent fallback to numpy. The port computes the same results, but is slower.

**Evidence:** on an 8-thread Intel Core i5-1135G7, with random codes, C
compiled with `-O3 -march=native -fopenmp` (times vary by about ±20% between
runs on this laptop):

| Function | Code | C, 1 / 8 threads | numba, 1 / 8 threads |
|---|---|---|---|
| `weight_distribution` | [256, 24] | 56 / 16 ms | 62 / 17 ms |
| `weight_distribution` | [512, 26] | 223 / 61 ms | 401 / 89 ms |
| `min_distance` | [200, 21] | 6 / 2.0 ms | 8 / 2.9 ms |
| `weight_vector` | [256, 24] | 41 / 30 ms | 53 / 17 ms |
| `min_distance_batch` | 64 × [120, 18] | 44 / 12 ms | 69 / 18 ms |
| `min_distance`, per call | [50, 12] | 32 / 24 µs | 42 / 33 µs |

Numba is 1.1 to 1.9 times slower, except for `weight_vector` with 8 threads,
where it is faster. Each evaluation also loads the compiled functions from
numba's cache (about 0.25 s), or compiles them (about 5 s) on a CPU it hasn't
seen. The effect on the search hasn't been seen yet: an evaluation of the
starting program on [200, 21] (3 seeds of 20 s) found the same codes with
both. The numpy fallback found codes one unit of distance worse.

**Proposed fix:** go back to the C enumerator, compiled with
`-O3 -mpopcnt -fopenmp` instead of `-march=native`. Counting bits is the hot
instruction: with `-mpopcnt`, the speed is that of `-march=native` within
about 20% either way, and the library runs on any x86-64 CPU from about 2008
on. With plain `-O3`, the compiler counts bits in software, which is 2 to 4
times slower. Fall back to `-O3 -mpopcnt` without OpenMP, then to `-O3` for
compilers that reject `-mpopcnt` (e.g. on ARM), and keep the numba port where
no C compiler is available, in place of numpy.
The C source isn't in this repository: it comes with the toolkit's original
version, from its author (see `examples/linear_codes_tk/README.md`).

## Programs with no valid patches fail with a misleading message

Programs that never produce a valid patch are recorded as `invalid`
with "No such file or directory" instead.

## A made-up zero remains.

`examples/novelty_generator/evaluate.py` still uses 0.0 when a judge's reply has no score, and marks the
program as correct. It should fail the evaluation instead.

