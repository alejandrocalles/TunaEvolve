"""lc_toolkit: building blocks for searching binary linear codes [n, k] with large minimum distance.

Layers (each module imports only from the ones above it):

    lc_core      Cand, Budget, GF(2) linear algebra, constants
    lc_score     the ONE exact scorer (Gray-code enumerator, k <= 26): everything is judged by exact (d, A_d)
    lc_algebra   polynomials over GF(2), factorisation of x^m+1, tables for GF(2^s)
    lc_engine    exact local search over generator columns (k <= 24), param_search, best_column
    lc_ops       operators: subcode / supercode / add columns / glue / derive
    lc_families  seed families: quasi-cyclic, cyclic parents, concatenated, Goppa
    lc_runtime   run_lanes: safe lane runner + telemetry for the evaluator

This file is the facade.  It re-exports the public API as `tk.<name>` and generates the prompt text that tells the
evolving program what is available (`python lc_toolkit.py` prints it).  A generator matrix G is a (k, n) uint8 array.
"""

from __future__ import annotations

import inspect

from lc_algebra import *  # noqa: F401,F403
from lc_core import *  # noqa: F401,F403
from lc_engine import *  # noqa: F401,F403
from lc_families import *  # noqa: F401,F403
from lc_ops import *  # noqa: F401,F403
from lc_runtime import *  # noqa: F401,F403
from lc_score import *  # noqa: F401,F403

# What the evolving program is told about, grouped for the prompt.  Single source of truth: the prompt lists exactly these.
EXPORT_GROUPS = {
    "Scoring and bookkeeping": [
        "Budget", "Cand", "scored", "key", "exact", "exact_batch", "spectrum", "valid", "rank", "rowspace_key",
        "random_code", "divisors", "griesmer_max_d", "profile",
    ],
    "Seed families (build a code from n,k alone; return [] when not applicable)": [
        "qc_codes", "parent_codes", "concat_codes", "goppa_codes",
    ],
    "Operators (code -> code)": [
        "derive", "select_columns", "expurgate", "augment", "lengthen", "best_column", "construction_x", "plotkin",
        "extend_parity", "puncture_cols", "shorten", "small_code",
    ],
    "Local search": ["column_search", "param_search"],
    "Primitives for building your own constructions": [
        "solve", "dual", "nullspace", "rref", "weight_vector", "low_words", "encode", "orbit_span", "shift_perm",
        "permute_columns", "qc_generator", "factor_xm1", "pmul", "pdivmod", "pgcd", "gf_tables", "gf_mul", "gf_inv", "gf_eval",
        "gf_expand", "subfield_subcode", "concatenate",
    ],
    "Scaffolding": ["run_lanes", "note", "explain"],
}
EXPORTS = [name for names in EXPORT_GROUPS.values() for name in names]

STRATEGY_GUIDE = """\
ORGANISATION (generic; not specific to any [n,k])
Score = exact (d, then fewer words of weight d).  Judge every candidate with exact()/scored(); never trust a proxy.

SEED FAMILIES have different failure modes, so none is best for every [n,k]; each returns [] when it does not apply:
 - qc_codes(n,k,m)      quasi-cyclic at the target length for an odd divisor m of n (m = n: cyclic); gens>1 sums several
                        generators (needed when k > m).  Needs a factor subset of x^m+1 with the right degree sum.
 - parent_codes(n,k)    cyclic / BCH-type codes of LONGER length (n..1.35n) and their parity extensions, cut down to
                        [n,k] with derive().  Any n works (powers of 2 included).
 - concat_codes(n,k,s)  GF(2^s) quasi-cyclic outer code x simplex inner code (s=2,3,4); needs n much larger than k.
 - goppa_codes(n,k)     random binary Goppa codes: about random-code quality at low rate.
 - random_code + column_search: no algebra at all; always applicable.
OPERATORS turn one code into another:
 - length     select_columns / puncture_cols (delete), lengthen / extend_parity (add), shorten (length and dimension)
 - dimension  expurgate (subcode), augment (supercode)
 - glue       construction_x (subcode chain + tail code), plotkin (u|u+v)
 - derive(G,n,k) chains them: fix the length, then the dimension.
 - best_column(G) is the exact best single column to append (all 2^k candidates scored at once).
LOCAL SEARCH: column_search (exact annealing over columns; breaks algebraic structure) and param_search (search over the
parameters of a family; structure survives).  cycle_seconds re-heats, higher T0 escapes plateaus, guided=0 is pure random.
PRIMITIVES are the pieces constructions are made of, not constructions themselves:
 - algebra     GF(2^s) arithmetic (gf_tables gives exp/log of a primitive element alpha; gf_mul, gf_inv, gf_eval),
               subfield_subcode(H, s) (binary code whose parity checks are a GF(2^s) matrix H; the choice of H is the
               design), concatenate(M, s, inner) (outer GF(2^s) code with a binary inner code), polynomials over GF(2)
               as ints (pmul, pdivmod, pgcd, factor_xm1).
 - symmetry    orbit_span(vectors, perms): the smallest code containing the vectors and closed under ANY list of
               coordinate permutations (shift_perm builds cyclic and block-cyclic ones); permute_columns reorders.
 - linear      solve, nullspace, dual, rref: impose "contains this word", "is orthogonal to that one", ...
 - words       low_words / encode / weight_vector expose the exact low-weight words of a code (k<=24): the data a repair or
               gluing step needs.
SCAFFOLDING: run_lanes(lanes, n, k, budget) runs independent lanes [(name, weight, fn)] on their own time slices, survives
exceptions and invalid output, scores and dedupes the results; the evaluator shows the model what each lane achieved.
What to seed with, what to derive from what, and how to split the budget is the job of the evolving program.
BUDGET DISCIPLINE: give every lane its own slice (budget.slice(frac)); never let one lane consume the whole budget;
return the best exact candidate seen (valid(), rank k).  Dedupe with rowspace_key().  Engines need k<=24, exact() k<=26.
"""


def describe() -> str:
    """Compact API listing grouped by purpose (signature + first doc line), generated from the code itself."""
    lines = []
    for group, names in EXPORT_GROUPS.items():
        lines.append(f"## {group}")
        for name in names:
            obj = globals()[name]
            try:
                sig = str(inspect.signature(obj)).replace("'", "")
            except (TypeError, ValueError):
                sig = ""
            if name == "Cand":
                sig = "(d, a, G)  # also .key and .score"
            doc = (inspect.getdoc(obj) or "").strip().splitlines()
            lines.append(f"{name}{sig}\n    {doc[0] if doc else ''}")
    return "\n".join(lines)


def prompt_text() -> str:
    return "AVAILABLE TOOLKIT (import as `tk`; already imported in the program)\n" + describe() + "\n\n" + STRATEGY_GUIDE


if __name__ == "__main__":
    print(prompt_text())
