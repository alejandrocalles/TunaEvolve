# `DatabaseConfig`

The program database: where it is stored, how the population is split into
islands, which programs are kept as elites, how the parent and the
inspirations of each generation are chosen, and the snapshots that let other
machines read it.

| | |
|---|---|
| Class | `shinka.database.DatabaseConfig` ([`shinka/database/dbase.py`](../../../../shinka/database/dbase.py)) |
| YAML key | `db_config` |
| Set in | `configs/database/island_small.yaml`, `island_medium.yaml`, `island_large.yaml` |
| Read by | `ProgramDatabase` and its helpers: `islands.py` (islands, migration), `parents.py` (parent selection), `inspirations.py` (inspirations); `DatabaseSnapshots` (`snapshots.py`), in both runners |
| Origin | ShinkaEvolve. TunaEvolve added the snapshot settings |

```yaml
db_config:
  _target_: shinka.database.DatabaseConfig
  db_path: "evolution_db.sqlite"
  num_islands: 2
  archive_size: 20
  elite_selection_ratio: 0.3
  num_archive_inspirations: 4
  num_top_k_inspirations: 2
  migration_interval: 10
  migration_rate: 0.1
  island_elitism: true
  parent_selection_strategy: power_law
  exploitation_ratio: 0.2
```

## How a generation's context is chosen

In TunaEvolve, each generation samples its context **once**, and all its
branches share it (see
[evolution-config.md](../evolution/evolution-config.md#how-a-generation-runs)):

1. **An island** is drawn uniformly among the islands that have a correct
   program. Until *every* island has one, the initial program is used as the
   parent, without inspirations.
2. **A parent** is drawn from that island with `parent_selection_strategy`.
3. **Archive inspirations** (`num_archive_inspirations`) and **top-k
   inspirations** (`num_top_k_inspirations`) are drawn from the archive.
4. The parent, its score and the inspirations' code and scores go into the
   prompt.

New programs join their parent's island. Only correct programs have a score
and can be parents, elites or inspirations. Failed programs are stored too,
for the record and for training.

**Prompt length.** Each inspiration adds a whole program and its metrics to
the prompt. With training, the prompt is part of every preference pair, so
`num_archive_inspirations + num_top_k_inspirations` largely decides how
close the pairs come to `training_config.hyperparameters.max_length` and
`vllm_config.max_model_len` as programs grow.

## Storage

### `db_path`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"evolution_db.sqlite"` | `evolution_db.sqlite` |

The SQLite file of the database, **relative to `evo_config.results_dir`**:
the runner replaces it with `<results_dir>/<db_path>` at start-up. Keep a
plain file name. An absolute path would be appended to the results folder.
The web UI (`shinka_visualize`) reads this file.

A results folder that already has this file, with at least one program, is
resumed.

The database is in SQLite's WAL mode, which works only when every process
that opens it is on the same machine, even on a shared filesystem. Open it
only on the machine that runs the run, or once the run has stopped. From
other machines, read its [snapshots](#snapshots).

## Snapshots

With `snapshot_interval_minutes`, the runner copies the database at that
interval into `snapshots/evolution_db.<time>.sqlite` (the time of the copy, in
UTC), and once more at the end of each evolution period and when the run
stops, early or not. `uv run tuna_status` and `uv run tuna_export` read only
these copies, from any machine that sees the output folder (see
[The output folder](../../overview.md#snapshots-tuna_status-and-tuna_export)
in the overview). A snapshot can also restore a damaged database (see
[troubleshooting.md](../../troubleshooting.md#a-damaged-database)).

A snapshot is consistent (one state of the database, copied in a single step
of SQLite's backup API, which doesn't block the runner), never changes once
written, and needs no `-wal` or `-shm` file: open it read-only with
`immutable=1`. It is written under a temporary name and renamed once
complete, so it is never seen half-written. The copy runs in a worker thread,
never two at once, and a failed copy is logged without stopping the run.
Both runners take them.

### `snapshot_interval_minutes`

| Type | Default | In `configs/` |
|---|---|---|
| `float \| None` | `None` | `null` |

The minutes between two snapshots, or `null` for none. The first one is
taken one interval after the runner starts. Each snapshot is a full copy of
the database, embeddings included: the log gives the size and time of each,
to choose an interval from. `10` suits most runs. Set it when the run will be
followed or analysed from another machine, e.g. on Bolt or from a cluster's
login node.

### `snapshot_keep`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `3` | `3` |

The number of snapshots kept: after each one, the oldest beyond this number
are deleted. The run uses that many times the size of its database on disk.

### `snapshot_dir`

| Type | Default | In `configs/` |
|---|---|---|
| `str \| None` | `None` | `null` |

The folder of the snapshots, relative to `evo_config.results_dir` unless
absolute. With `null`, `<results_dir>/snapshots`. Set it only to put them on
another filesystem. Give each run its own folder, since the oldest snapshots
in it are deleted, whichever run wrote them. `tuna_status` and `tuna_export`
find the folder in the run's `experiment_config.yaml`, so an absolute path
must be the same on the machines that read it.

## Islands

The population is split into islands that evolve apart: a parent and its
children stay on one island, and programs only move between islands through
migration. Separate islands keep several lines of search alive, where a
single population tends to converge on its best program.

### `num_islands`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `4` | `2` (`island_small`, `island_medium`), `5` (`island_large`) |

The number of islands. Generation 0 evaluates the initial program once and
stores a copy on each island, so each island starts with it. An island is
*initialized* once it has a correct program. Until all are, every
generation's parent is the initial program, with no inspirations.

- More islands explore more independently, but each gets fewer generations:
  with `num_generations: 20` and 4 islands, each island sees about 5
  generations. For short runs, use 1 or 2.
- Generation 0 is complete when the database holds `num_islands` programs
  (the initial program and its copies).
- `1` is a single population. `0` or less puts every program on island 0.

### `migration_interval`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `10` | `10` |

Migration is scheduled when a program of a generation that is a multiple of
this interval is added (generations 10, 20, ...). `0` or less turns
migration off.

In TunaEvolve, every program of such a generation schedules a migration, so
a migration runs once per branch of that generation:
`num_branches_per_generation` times. Each one moves `migration_rate` of each
island, so the total moved is larger than the rate suggests. Take this into
account when setting `migration_rate`. ShinkaEvolve adds one program per
generation, so migrates once.

### `migration_rate`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `0.1` | `0.1` (`island_small`, `island_large`), `0.0` (`island_medium`) |

The share of each island's programs that migrate, at least one per island.
Migrants are drawn at random among the island's correct programs of
generation 1 or later (the initial program and its copies never move). Each
is moved, not copied, to another island drawn at random. Its later children
then belong to its new island. `0` turns migration off, and so does
`num_islands` below 2.

### `island_elitism`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | `true` |

Keep each island's best program (of generation 1 or later) on its island
during migration, so an island never loses its lead to another.

## Archive

The archive is a single list, shared by all islands, of the best correct
programs of the run. It feeds the parent selection (`power_law` exploitation,
`weighted`) and all the inspirations.

### `archive_size`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `100` | `20` (`island_small`), `40` (`island_medium`, `island_large`) |

The number of programs the archive holds. Each correct program is added
while there is room. Once the archive is full, a new program replaces the
worst archived one if it scores higher. The copies of the initial program
are added too, one slot per island.

The archive is global, but parents and most inspirations are taken from the
archived programs *of one island*. If one island dominates the archive, the
other islands have few archived programs left. A small archive with many
islands makes this worse. As a rule of thumb, allow several slots per island:
`archive_size ≥ 5 × num_islands`.

`0` or less disables the archive: no top-k inspirations, and `power_law`
never exploits.

### `elite_selection_ratio`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `0.3` | `0.3` |

The share of the archive inspirations that are the best archived programs of
the parent's island (*elites*), rounded down: with 4 inspirations and `0.3`,
one elite. The rest are drawn at random from the island's archived programs.
A higher ratio shows the model more of the best code, and a lower one more
variety.

### `num_archive_inspirations`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `5` | `4` |

The number of archived programs shown to the model as examples, with their
code and scores. They are chosen in this order, skipping the parent and
duplicates, until there are enough:

1. the best program of the run, if it is correct (with
   `enforce_island_separation`, only if it is on the parent's island);
2. the elites of the parent's island (`elite_selection_ratio`);
3. random archived programs of the parent's island;
4. random archived programs of any island, unless `enforce_island_separation`
   is set.

With `0`, only top-k inspirations are shown. Without any inspiration, the
`cross` patch type is skipped.

### `num_top_k_inspirations`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `2` | `2` |

The number of best archived programs shown in addition, after excluding the
parent and the archive inspirations. They are taken from the whole archive,
or only from the parent's island with `enforce_island_separation`.

### `enforce_island_separation`

| Type | Default | In `configs/` |
|---|---|---|
| `bool` | `True` | not set |

Take every inspiration from the parent's island. The best program of the run
is only shown if it is on that island, and the top-k programs are the
island's best. With `false`, inspirations may come from other islands,
which shares ideas between islands without migration and reduces their
independence.

## Parent selection

### `parent_selection_strategy`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"power_law"` | `power_law` (default, `island_small`); `weighted` (`island_medium`, `island_large`) |

How the parent is drawn from the chosen island:

| Strategy | How | Parameters |
|---|---|---|
| `power_law` | Rank-based. With probability `exploitation_ratio`, from the island's archived programs; otherwise, from all its correct programs. Either way, the program of rank *i* (best first) is drawn with a probability proportional to *i*<sup>−α</sup> | `exploitation_ratio`, `exploitation_alpha` |
| `weighted` | From the island's archived programs, weighted by score and by how few children they have: w = sigmoid(λ · (score − median) / MAD) × 1 / (1 + children) | `parent_selection_lambda` |
| `beam_search` | The best program of the run is the parent until it has `num_beams` children; then the new best one. Ignores islands | `num_beams` |
| `best_of_n` | Always the initial program of the island: each generation samples new variants of the same program, with no evolution | none |

When a strategy finds no candidate, the best program (if it is on the island)
or a random correct program of the island is used instead.

`weighted` favors good programs that haven't been explored much. It spreads
the search better than `power_law` in long runs. In TunaEvolve, each
generation adds `num_branches_per_generation` children to its parent at once,
so the children penalty grows quickly. `best_of_n` is a useful baseline:
with training, it shows what training alone does for a fixed prompt.

### `exploitation_ratio`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `0.2` | `0.2` |

For `power_law`: the probability of drawing the parent from the island's
archived programs (the best of the run) rather than from all its correct
programs. Higher values focus the search on the best programs.

### `exploitation_alpha`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `1.0` | not set |

For `power_law`: the exponent α of the rank distribution. `0` draws uniformly,
and `1` gives the best program *n* times the probability of the *n*-th.
Higher values are greedier. Negative values favor the worst programs.

### `parent_selection_lambda`

| Type | Default | In `configs/` |
|---|---|---|
| `float` | `10.0` | `10.0` (`island_medium`, `island_large`) |

For `weighted`: the sharpness λ of the sigmoid on the normalized score. The
score is centered on the median of the island's archived programs, and
scaled by their median absolute deviation, so λ doesn't depend on the range
of the scores. High values make the choice nearly binary (above the median
or not). Values near 0 make it depend on the number of children alone.

### `num_beams`

| Type | Default | In `configs/` |
|---|---|---|
| `int` | `5` | not set |

For `beam_search`: how many children the current parent gets before the
strategy moves on to the best program. In TunaEvolve, one generation gives
its parent `num_branches_per_generation` children, so any value up to that
number switches parents after every generation.

## Embedding

### `embedding_model`

| Type | Default | In `configs/` |
|---|---|---|
| `str` | `"text-embedding-3-small"` | not set |

**Has no effect.** The database uses `evo_config.embedding_model` instead
(see [evolution-config.md](../evolution/evolution-config.md#embedding_model)).

## Checked at start-up

`snapshot_interval_minutes` must be positive or `null`, and `snapshot_keep`
an integer of at least 1. None of the other values is validated when the
class is created. An unknown
`parent_selection_strategy` only fails when a parent is first selected by
strategy (once every island has a correct program), with "Unknown parent
selection strategy".

## See also

- [evolution-config.md](../evolution/evolution-config.md): the generation loop
  these choices feed.
- [webui.md](../../../webui.md): browsing the database, islands and lineage
  of a run.
