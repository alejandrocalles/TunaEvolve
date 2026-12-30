"""lc_runtime: scaffolding that keeps an evolved program robust, and the telemetry it reports back to the evaluator.

`run_lanes` runs independent seed lanes each on its own slice of the budget, catches their exceptions, validates and
exact-scores everything they return, and records what every lane achieved.  An evolved program that uses it cannot
score zero because one lane crashed or ran long, and the evaluator can show the model which lane produced what.
"""

from __future__ import annotations

import time
from typing import List, Optional, Tuple

import numpy as np

from lc_core import Budget, Cand, gf2, random_code, rowspace_key, valid
from lc_score import encode, low_words, scored, spectrum

_TELEMETRY: list = []


def note(lane: str, cand: Optional[Cand] = None, seconds: float = 0.0, error: Optional[str] = None, count: int = 0,
         info: str = "", alloc: Optional[float] = None, why: str = "") -> None:
    """Record one line of telemetry; the evaluator prints it as feedback for every seed.  `info` is free text (<= 200
    chars: put the numbers you want to see next generation here), `alloc` the seconds the lane was given.  run_lanes
    calls this for every lane, so call it yourself only for extra measurements (lane name of your choice)."""
    _TELEMETRY.append(dict(lane=lane, d=None if cand is None else int(cand.d), a=None if cand is None else int(cand.a),
                           seconds=round(float(seconds), 1), error=error, count=int(count), info=str(info)[:200],
                           alloc=None if alloc is None else round(float(alloc), 1), why=str(why)[:160]))


_WHY: list = []


def explain(msg: str) -> None:
    """Call from inside a lane or family to say why it returned nothing or what it chose (e.g. 'no factor subset of
    x^m+1 has degree sum k').  run_lanes shows the text next to the lane in the feedback."""
    if len(_WHY) < 6:
        _WHY.append(str(msg)[:80])


def telemetry() -> list:
    """The telemetry recorded since the last telemetry_reset()."""
    return list(_TELEMETRY)


def telemetry_reset() -> None:
    _TELEMETRY.clear()


def run_lanes(lanes, n: int, k: int, budget, rng=None) -> Tuple[List[Tuple[str, Cand]], list]:
    """Run seed lanes safely.  lanes = [(name, weight, fn)] where fn(budget_slice) returns Cand objects or (k,n) matrices.

    Lane i gets weight_i / (sum of the weights still to run) of the time LEFT, so time a lane does not use rolls
    forward.  Exceptions are caught; every result is validated (valid(G,n,k)), exact-scored and de-duplicated by
    row space.  Returns (pool, report): pool = [(lane name, Cand)] best first (never empty: a random code is added
    if every lane failed); report = one dict per lane with best d/A_d, seconds used, seconds allocated, error, number of codes and the explain() text."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    pool: List[Tuple[str, Cand]] = []
    report: list = []
    seen = set()
    left = float(sum(w for _, w, _ in lanes))
    for name, w, fn in lanes:
        t0 = time.monotonic()
        err, got = None, []
        _WHY.clear()
        sl = budget.slice(w / left if left > 0 else 1.0)
        try:
            got = list(fn(sl) or [])
        except Exception as e:  # a crashing lane must not take the program down
            err = f"{type(e).__name__}: {e}"[:160]
        left -= w
        mine: List[Cand] = []
        for item in got:
            try:
                G = item.G if isinstance(item, Cand) else gf2(item)
                if not valid(G, n, k):
                    continue
                rk = rowspace_key(G)
                if rk in seen:
                    continue
                seen.add(rk)
                mine.append(item if isinstance(item, Cand) else scored(G))
            except Exception:
                continue
        pool += [(name, c) for c in mine]
        best = max(mine, key=lambda c: c.key) if mine else None
        why = "; ".join(_WHY)
        report.append(dict(lane=name, d=None if best is None else best.d, a=None if best is None else best.a,
                           seconds=round(time.monotonic() - t0, 1), alloc=round(sl.total, 1), error=err, count=len(mine), why=why))
        note(name, best, time.monotonic() - t0, err, len(mine), alloc=sl.total, why=why)
    if not pool:
        pool.append(("random", scored(random_code(n, k, rng))))
    pool.sort(key=lambda t: t[1].key, reverse=True)
    return pool, report


def profile(G) -> dict:
    """Structure of a code: d, A_d, whether all weights are even, and (k <= 24) how the minimum-weight words sit on
    the coordinates: how many coordinates they touch and the largest number of them through one coordinate."""
    G = gf2(G)
    sp = spectrum(G)
    d = next(i for i in range(1, len(sp)) if sp[i])
    out = dict(n=int(G.shape[1]), k=int(G.shape[0]), d=int(d), A_d=int(sp[d]), even=all(sp[i] == 0 for i in range(1, len(sp), 2)),
               lowest={i: int(sp[i]) for i in range(d, min(len(sp), d + 4)) if sp[i]})
    if G.shape[0] <= 24:
        msgs, w = low_words(G, d)
        if len(msgs):
            cover = encode(G, msgs).sum(0)
            out.update(touched=int((cover > 0).sum()), max_through_coord=int(cover.max()))
    return out


__all__ = ["run_lanes", "note", "explain", "telemetry", "telemetry_reset", "profile"]
