"""lc_ops: operators that turn one code into another (parent -> child).

  columns:    select_columns (delete, in lc_engine), lengthen (add), extend_parity, puncture_cols, shorten
  dimension:  expurgate (subcode), augment (supercode)
  glue:       construction_x, plotkin
  symmetry:   shift_perm, permute_columns, orbit_span (codes with a prescribed automorphism group)
  pipeline:   derive = fix the length, then the dimension
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from lc_core import ENGINE_MAX_K, Budget, Cand, basis, gf2, nullspace, random_code, rank
from lc_engine import best_column, column_search, select_columns
from lc_score import cols_to_ints, exact, ints_to_cols, parity, scored, weight_vector


def expurgate(G, k: int, budget, rng=None, beta: float = 3.0, target_d: Optional[int] = None) -> Cand:
    """Best k-dim SUBCODE of the [n,K] code G (k < K <= 24), chosen to avoid the parent's low-weight words.

    Picks K-k parity functionals on the message space that are nonzero on the low-weight parent words,
    so those words are not in the subcode.

    Raises the distance target step by step (t = d_parent+1, +2, ...) and keeps the last t it can reach.
    If target_d is given, only that distance is attempted.  Returns the exact Cand of the subcode."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    G = gf2(G)
    K, n = G.shape
    if not k < K <= ENGINE_MAX_K:
        raise ValueError("need k < K <= 24")
    r = K - k
    w = weight_vector(G)
    d0 = int(w[1:].min())
    best = None
    t = target_d if target_d else d0 + 1
    while not budget.expired():
        S = np.flatnonzero(w < t)
        S = S[S > 0]
        if len(S) > 3_000_000:
            break
        Su = S.astype(np.uint32)
        wt = beta ** (t - w[S].astype(np.float64))
        sub = budget.slice(0.5)
        A = None
        bestE = None
        while not sub.expired():  # randomized hill-climb with restarts
            a = [int(rng.integers(1, 1 << K)) for _ in range(r)]
            while rank(ints_to_cols(a, K).T) != r:  # functionals must be independent
                a = [int(rng.integers(1, 1 << K)) for _ in range(r)]
            syn = np.zeros(len(S), dtype=np.int64)
            for i, ai in enumerate(a):
                syn |= parity(Su & ai).astype(np.int64) << i
            E = float(wt[syn == 0].sum())
            stall = 0
            while E > 0 and stall < 400 * r and not sub.expired():
                i = int(rng.integers(r))
                b = int(rng.integers(K))
                bit = ((Su >> b) & 1).astype(np.int64) << i
                syn2 = syn ^ bit
                E2 = float(wt[syn2 == 0].sum())
                if E2 <= E:
                    na = list(a)
                    na[i] ^= 1 << b
                    if na[i] and rank(ints_to_cols(na, K).T) == r:
                        stall = 0 if E2 < E else stall + 1
                        a, syn, E = na, syn2, E2
                        continue
                stall += 1
            if bestE is None or E < bestE:
                bestE, A = E, a
            if E == 0:
                break
        if A is None or bestE is None:
            break
        Hm = ints_to_cols(A, K).T  # (r, K) rows are functionals
        Bk = nullspace(Hm)  # (k, K)
        if Bk.shape[0] != k:
            break
        cand = scored((Bk.astype(np.int64) @ G.astype(np.int64)) % 2)
        if best is None or cand.key > best.key:
            best = cand
        if bestE > 0 or target_d:
            break
        t += 1
    if best is None:  # no time: trivial subcode
        best = scored(basis(G)[:k])
    return best


def augment(G, k_new: int, budget, rng=None) -> Cand:
    """[n,k] -> [n,k_new] supercode (k_new <= 26): add rows chosen against the exact (d, -A_d).

    Each row is found by random sampling plus bit-flip hill climbing."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    cur = basis(G)
    n = cur.shape[1]
    while cur.shape[0] < k_new:
        part = budget.slice(1.0 / (k_new - cur.shape[0]))
        bestv, bestk, tries = None, None, 0
        while not part.expired() or bestv is None:
            if bestv is None or tries < 24:
                v = rng.integers(0, 2, n).astype(np.uint8)
            else:
                v = bestv.copy()
                for j in rng.integers(0, n, size=1 + int(rng.integers(2))):
                    v[j] ^= 1
            tries += 1
            d, a = exact(np.vstack([cur, v]), abort_below=bestk[0] if bestk else None)
            if a >= 0 and d > 0 and (bestk is None or (int(d), -int(a)) >= bestk):
                bestv, bestk = v, (int(d), -int(a))
        cur = np.vstack([cur, bestv])
    return scored(cur)


def lengthen(G, n_new: int, budget, rng=None) -> Cand:
    """[n,k] -> [n_new,k] (k <= 24): append the exact best columns, then polish.

    Appends best_column one at a time, then spends what is left of the budget on a free column_search.
    Never worse than the greedy result."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    G = gf2(G)
    k, n = G.shape
    if n_new <= n:
        return scored(G)
    cols = list(cols_to_ints(G))
    while len(cols) < n_new:
        if budget.expired():
            cols.append(int(rng.integers(1, 1 << k)))
        else:
            cols.append(best_column(ints_to_cols(cols, k)))
    out = scored(ints_to_cols(cols, k))
    if not budget.expired():
        out = max(out, column_search(out.G, budget, rng), key=lambda c: c.key)
    return out


def derive(G, n: int, k: int, budget, rng=None) -> Cand:
    """Turn ANY parent generator into an [n,k] code (parent dimension <= 24): fix the length, then the dimension.

    First the LENGTH: select_columns (delete columns) if longer, lengthen (add columns) if shorter.  Then the
    DIMENSION at the final length, where the true low-weight words are visible: expurgate (subcode) if the parent
    has more rows, augment if fewer."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    cur = basis(G)
    K, N = cur.shape
    steps = int(K != k) + int(N != n)
    if steps == 0:
        return scored(cur)
    if N > n:
        cur = select_columns(cur, n, budget.slice(1.0 / steps), rng).G
    elif N < n:
        cur = lengthen(cur, n, budget.slice(1.0 / steps), rng).G
    if K > k:
        return expurgate(cur, k, budget.slice(1.0), rng)
    if K < k:
        return augment(cur, k, budget.slice(1.0), rng)
    return scored(cur)


def small_code(t: int, a: int, budget=0.5, rng=None) -> np.ndarray:
    """A good small [t, a] tail code (repetition for a=1, annealed otherwise)."""
    if a == 1:
        return np.ones((1, t), dtype=np.uint8)
    rng = rng or np.random.default_rng()
    return column_search(random_code(t, a, rng), budget, rng).G


def construction_x(G1, G2, tail) -> np.ndarray:
    """Construction X: [n1+t, k1] code from a subcode chain C2 < C1 and a tail, d >= min(d(C2), d(C1)+d(tail)).

    C2 = rowspace(G2) must be a subcode of C1 = rowspace(G1); a = k1-k2; `tail` is an a x t generator of the tail code."""
    G1, G2, T = basis(G1), basis(G2), gf2(tail)
    k1, n1 = G1.shape
    k2 = G2.shape[0]
    a = k1 - k2
    if rank(np.vstack([G1, G2])) != k1:
        raise ValueError("G2 is not a subcode of G1")
    if T.shape[0] != a:
        raise ValueError(f"tail needs {a} rows, got {T.shape[0]}")
    cur, R = G2.copy(), []
    r = k2
    for row in G1:
        if rank(np.vstack([cur, row])) > r:
            cur = np.vstack([cur, row])
            R.append(row)
            r += 1
            if r == k1:
                break
    R = np.array(R, dtype=np.uint8).reshape(a, n1)
    top = np.hstack([G2, np.zeros((k2, T.shape[1]), dtype=np.uint8)])
    bot = np.hstack([R, T])
    return np.vstack([top, bot])


def plotkin(G1, G2) -> np.ndarray:
    """(u | u+v) construction: [n,k1,d1] and [n,k2,d2] -> [2n, k1+k2, min(2*d1, d2)]."""
    G1, G2 = gf2(G1), gf2(G2)
    if G1.shape[1] != G2.shape[1]:
        raise ValueError("plotkin needs two codes of the same length")
    n = G1.shape[1]
    return np.vstack([np.hstack([G1, G1]), np.hstack([np.zeros((G2.shape[0], n), dtype=np.uint8), G2])])



def permute_columns(G, perm) -> np.ndarray:
    """Reorder the coordinates: column j of the result is column perm[j] of G."""
    return np.ascontiguousarray(gf2(G)[:, np.asarray(perm, dtype=np.int64)])


def shift_perm(m: int, ell: int = 1, step: int = 1) -> np.ndarray:
    """The coordinate permutation 'cyclic shift by `step` inside each of `ell` blocks of length m' (ell=1: cyclic)."""
    t = (np.arange(m) + step) % m
    return np.concatenate([b * m + t for b in range(ell)])


def orbit_span(vectors, perms) -> np.ndarray:
    """Smallest binary code containing `vectors` and closed under every coordinate permutation in `perms`.

    A permutation p acts on a word v as v -> v[p].  The result has all of `perms` as automorphisms, so cyclic and
    quasi-cyclic codes (shift_perm), dihedral, affine or any other prescribed symmetry group are special cases.
    Returns a basis (rows); it can be larger than you want if the vectors generate a big module."""
    V = gf2(np.atleast_2d(vectors))
    n = V.shape[1]
    perms = [np.asarray(p, dtype=np.int64) for p in perms]
    to_int = lambda row: int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
    basis_: list = []  # (pivot bit, int row) in insertion order: reducing in this order clears every pivot
    rows: list = []
    queue = list(V)
    while queue:
        v = queue.pop()
        x = to_int(v)
        for piv, r in basis_:
            if (x >> piv) & 1:
                x ^= r
        if x == 0:
            continue
        basis_.append(((x & -x).bit_length() - 1, x))
        rows.append(v)
        queue.extend(v[p] for p in perms)
    return basis(np.array(rows, dtype=np.uint8)) if rows else np.zeros((0, n), dtype=np.uint8)


__all__ = ["expurgate", "augment", "lengthen", "derive", "small_code", "construction_x", "plotkin", "permute_columns",
           "shift_perm", "orbit_span"]
