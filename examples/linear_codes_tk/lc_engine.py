"""lc_engine: exact local search over generator columns, and the exact best-column primitive.

`_anneal` keeps ALL 2**k message weights (k <= 24) and scores a column move on the low-weight shell, so every move is
judged exactly.  free mode = replace a column by any vector (polish / escape / regrow); pool mode = swap columns of a
fixed pool (puncturing / combining).  `param_search` is the same idea one level up: local search over the PARAMETERS
of a structured family, so algebraic structure survives.
"""

from __future__ import annotations

import math
import time
from typing import Optional

import numpy as np

from lc_core import ENGINE_MAX_K, Budget, Cand, gf2, rank, rref
from lc_score import (cols_to_ints, exact, ints_to_cols, parity, parity_table, scored, weight_vector,
                      weights_from_cols)


def _anneal(cols, k, budget, rng, pool=None, init_idx=None, T0=0.30, T1=0.03, guided=0.7,
            slack=2, a_scale=None, cycle_seconds=None):
    """Simulated annealing over generator columns with exact incremental weights.

    free mode  (pool is None): a move replaces column j by any point of F_2^k.
    pool mode: columns must come from `pool` (ints); a move swaps a used pool column for an unused one.
    Energy = -d + A_d / (A_d + a_scale): d dominates, A_d breaks ties, both exact."""
    cols = np.array(cols, dtype=np.int64)
    n = len(cols)
    w = weights_from_cols(cols, k)
    cols32 = cols.astype(np.uint32)
    if pool is not None:
        pool = np.asarray(pool, dtype=np.int64)
        pool32 = pool.astype(np.uint32)
        slot = np.array(init_idx, dtype=np.int64)
        unused = np.ones(len(pool), dtype=bool)
        unused[slot] = False

    st = {}

    def refresh():
        d = int(w[1:].min())
        S = np.flatnonzero(w <= d + slack)
        S = S[S > 0]
        wS = w[S]
        st.update(d=d, S=S, Su=S.astype(np.uint32), wS=wS, A=int((wS == d).sum()), minidx=np.flatnonzero(wS == d))

    refresh()
    scale = float(a_scale) if a_scale else max(4.0, float(st["A"]))

    def energy(d, A):
        return -d + A / (A + scale)

    best_key = (st["d"], -st["A"])
    best_cols = cols.copy()
    total = max(1e-9, budget.left())
    t_start = time.monotonic()
    nbits_cache = {}
    while not budget.expired():
        el = time.monotonic() - t_start
        frac = ((el % cycle_seconds) / cycle_seconds) if cycle_seconds else min(1.0, el / total)
        T = T0 * (T1 / T0) ** frac
        d, A, S, Su, wS = st["d"], st["A"], st["S"], st["Su"], st["wS"]
        j = int(rng.integers(n))
        if pool is None:
            c_new = int(rng.integers(1, 1 << k))
            if rng.random() < guided and len(st["minidx"]):
                u = int(S[st["minidx"][rng.integers(len(st["minidx"]))]])
                zero = np.flatnonzero(parity(cols32 & u) == 0)
                if len(zero):
                    j = int(zero[rng.integers(len(zero))])
                if bin(u & c_new).count("1") % 2 == 0:
                    bits = nbits_cache.get(u)
                    if bits is None:
                        bits = nbits_cache[u] = [b for b in range(k) if (u >> b) & 1]
                    c_new ^= 1 << bits[int(rng.integers(len(bits)))]
                    if c_new == 0:
                        continue
            p_new = -1
        else:
            ui = np.flatnonzero(unused)
            if len(ui) == 0:
                break
            p_new = int(ui[rng.integers(len(ui))])
            if rng.random() < guided and len(st["minidx"]):
                u = int(S[st["minidx"][rng.integers(len(st["minidx"]))]])
                zero = np.flatnonzero(parity(cols32 & u) == 0)
                if len(zero):
                    j = int(zero[rng.integers(len(zero))])
                one = ui[parity(pool32[ui] & u) == 1]
                if len(one):
                    p_new = int(one[rng.integers(len(one))])
            c_new = int(pool[p_new])
        c_old = int(cols[j])
        if c_new == c_old:
            continue
        nw = wS + parity(Su & c_new) - parity(Su & c_old)
        nd = int(nw.min())
        nA = int((nw == nd).sum())
        dE = energy(nd, nA) - energy(d, A)
        if dE <= 0 or rng.random() < math.exp(-dE / max(T, 1e-9)):
            w += parity_table(c_new, k)
            w -= parity_table(c_old, k)
            cols[j] = c_new
            cols32[j] = c_new
            if pool is not None:
                unused[int(slot[j])] = True
                unused[p_new] = False
                slot[j] = p_new
            refresh()
            kk = (st["d"], -st["A"])
            if kk > best_key:
                best_key, best_cols = kk, cols.copy()
    return best_key, best_cols


def column_search(G, budget, rng=None, T0: float = 0.15, T1: float = 0.02, guided: float = 0.7,
                  cycle_seconds: Optional[float] = None) -> Cand:
    """Exact annealing over generator columns (k <= 24): THE local-search engine.

    Each move replaces one column; with probability `guided` the move targets a random minimum-weight word
    (remove a column that is 0 on it, add one that is 1 on it).  T0/T1 are start/end temperatures in units of
    one unit of distance; cycle_seconds re-heats periodically.  Never returns anything worse than the input."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    G = gf2(G)
    k = G.shape[0]
    if k > ENGINE_MAX_K:
        raise ValueError(f"column_search supports k <= {ENGINE_MAX_K}")
    if rank(G) != k:
        raise ValueError("column_search needs a full-rank generator matrix")
    _, cols = _anneal(cols_to_ints(G), k, budget, rng, T0=T0, T1=T1, guided=guided, cycle_seconds=cycle_seconds)
    return scored(ints_to_cols(cols, k))


def select_columns(pool_G, n_keep: int, budget, rng=None, init_idx=None, T0: float = 0.15, T1: float = 0.02,
                   guided: float = 0.7, cycle_seconds: Optional[float] = None) -> Cand:
    """Choose n_keep columns of pool_G (k x N, N >= n_keep) to maximise (d, -A_d)  -- exact (k <= 24).

    This single call is puncturing (pool = a longer parent code), shortening-by-selection, combining two codes
    (pool = hstack([G1, G2])) and regrowing (pool = parent columns + fresh random columns)."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    P = gf2(pool_G)
    k, N = P.shape
    if k > ENGINE_MAX_K:
        raise ValueError(f"select_columns supports k <= {ENGINE_MAX_K}")
    if not 1 <= n_keep <= N:
        raise ValueError("need 1 <= n_keep <= number of pool columns")
    pool = cols_to_ints(P)
    if init_idx is None or rank(P[:, np.asarray(init_idx, dtype=np.int64)]) != k:
        init_idx = _rank_k_start(P, n_keep, rng)  # random start that spans F_2^k
    init_idx = np.asarray(init_idx, dtype=np.int64)
    cols0 = pool[init_idx]
    _, cols = _anneal(cols0, k, budget, rng, pool=pool, init_idx=init_idx, T0=T0, T1=T1, guided=guided,
                      cycle_seconds=cycle_seconds)
    return scored(ints_to_cols(cols, k))


def _rank_k_start(P, n_keep, rng):
    """Indices of n_keep pool columns whose span is full (rank k), chosen randomly."""
    k, N = P.shape
    order = [int(i) for i in rng.permutation(N)]
    R, piv = rref(P[:, order])
    must = [order[c] for c in piv]
    if len(must) < k:
        raise ValueError("pool does not span F_2^k")
    taken = set(must)
    rest = [i for i in order if i not in taken]
    return np.array(must + rest[: max(0, n_keep - len(must))], dtype=np.int64)[:n_keep]


def param_search(build, x0, mutate, budget, rng=None) -> Cand:
    """Local search INSIDE a structured family, so the algebraic structure never breaks.

    x is any parameter object (QC polynomials, GF(q) circulant coefficients, a support set ...);
    build(x) -> (k, n) generator or None; mutate(x, rng) -> a changed COPY of x.
    A move is kept when the exact (d, -A_d) does not get worse (equal moves let it drift along plateaus);
    anything below the current d is rejected by early abort.  Returns the best Cand seen."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    x = x0
    cur = scored(build(x0))
    best = cur
    while not budget.expired():
        y = mutate(x, rng)
        G = build(y)
        if G is None:
            continue
        d, a = exact(G, abort_below=cur.d)
        if a < 0 or (int(d), -int(a)) < cur.key:
            continue
        cur = Cand(int(d), int(a), gf2(G))
        x = y
        if cur.key > best.key:
            best = cur
    return best


def _fwht(a):
    """Walsh-Hadamard transform of an int array of length 2**k: out[c] = sum_u a[u] * (-1)**parity(u & c)."""
    a = np.asarray(a, dtype=np.int32).copy()
    h = 1
    while h < a.size:
        a = a.reshape(-1, 2, h)
        a = np.stack((a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]), axis=1)
        h *= 2
    return a.reshape(-1)


def best_column(G):
    """EXACT best single column to append to G (k <= 24), by one Walsh-Hadamard transform over all 2**k candidates.

    Maximises (d', -A_d') of the [n+1,k] code; the transform of the minimum-weight shell scores every candidate."""
    G = gf2(G)
    k = G.shape[0]
    w = weight_vector(G)
    d = int(w[1:].min())
    S0 = (w == d)
    S0[0] = False
    S1 = (w == d + 1)
    f0 = _fwht(S0).astype(np.int64)
    f1 = _fwht(S1).astype(np.int64)
    J = f0 * (2 * int(S1.sum()) + 1) + f1  # minimise: words left at weight d first, then at d+1
    J[0] = np.iinfo(np.int64).max
    return int(J.argmin())


__all__ = ["column_search", "select_columns", "param_search", "best_column"]
