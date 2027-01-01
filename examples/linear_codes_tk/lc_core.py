"""lc_core: shared types and GF(2) linear algebra (no search, no scoring).

A generator matrix G is a (k, n) uint8 array.  The code is its row space; `Cand` is a scored candidate.
"""

from __future__ import annotations

import time
from typing import List, NamedTuple, Optional

import numpy as np

SCORE_BASE = 10**8  # combined score = d * SCORE_BASE - A_d  (valid while A_d < 1e8, i.e. k <= 26)
ENGINE_MAX_K = 24   # the incremental engines hold all 2**k message weights as int16


class Cand(NamedTuple):
    """A scored candidate: exact minimum distance d, A_d, and the generator matrix."""

    d: int
    a: int
    G: np.ndarray

    @property
    def key(self):
        return (self.d, -self.a)

    @property
    def score(self):
        return self.d * SCORE_BASE - self.a


class Budget:
    """Wall-clock budget: .left() seconds remaining, .used(), .expired(), .slice(frac) = child holding that FRACTION OF WHAT IS LEFT NOW (successive slices shrink: three slice(0.3) give 30%, 21%, 14.7% of the original)."""

    def __init__(self, seconds: float):
        self.total = float(seconds)
        self.t0 = time.monotonic()

    @classmethod
    def of(cls, x):
        return x if isinstance(x, Budget) else cls(float(x))

    def used(self) -> float:
        return time.monotonic() - self.t0

    def left(self) -> float:
        return max(0.0, self.total - self.used())

    def expired(self) -> bool:
        return self.left() <= 0.0

    def slice(self, frac: float = 0.5, at_most: Optional[float] = None) -> "Budget":
        """Child budget = frac of what is LEFT now (optionally capped).  The parent keeps running."""
        s = self.left() * float(frac)
        if at_most is not None:
            s = min(s, float(at_most))
        return Budget(s)


# ----------------------------------------------------------------------------
# GF(2) matrices
# ----------------------------------------------------------------------------

def gf2(G) -> np.ndarray:
    return (np.asarray(G, dtype=np.int64) & 1).astype(np.uint8)


def rref(G):
    """Reduced row echelon form over GF(2): (nonzero rows, pivot columns)."""
    A = gf2(G).copy()
    rows, cols = A.shape
    r, piv = 0, []
    for c in range(cols):
        if r == rows:
            break
        nz = np.flatnonzero(A[r:, c])
        if nz.size == 0:
            continue
        p = int(nz[0]) + r
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        piv.append(c)
        r += 1
    return A[:r], piv


def rank(G) -> int:
    """Rank over GF(2)."""
    return len(rref(G)[1])


def basis(G) -> np.ndarray:
    return rref(G)[0]


def rowspace_key(G) -> bytes:
    """Canonical key of the code (row space).  Use it to drop clones of a code you already have."""
    return rref(G)[0].tobytes()


def valid(G, n: int, k: int) -> bool:
    """True if G is a 0/1 matrix of shape (k, n) with rank k over GF(2)."""
    G = np.asarray(G)
    return G.shape == (k, n) and bool(np.isin(G, (0, 1)).all()) and rank(G) == k


def random_code(n: int, k: int, rng=None) -> np.ndarray:
    """Random systematic [n, k] code (always full rank)."""
    rng = rng or np.random.default_rng()
    return np.hstack([np.eye(k, dtype=np.uint8), rng.integers(0, 2, (k, n - k), dtype=np.uint8)])


def divisors(n: int) -> List[int]:
    """All divisors of n."""
    return [d for d in range(1, n + 1) if n % d == 0]


def griesmer_max_d(n: int, k: int) -> int:
    """Largest d allowed by the Griesmer bound (says nothing about what is achievable)."""
    best = 1
    for d in range(1, n + 1):
        if sum(-(-d // (1 << i)) for i in range(k)) <= n:
            best = d
    return best


def extend_parity(G) -> np.ndarray:
    """[n,k,d] -> [n+1,k,d or d+1]: append the overall parity column."""
    G = gf2(G)
    return np.hstack([G, (G.sum(axis=1) % 2).astype(np.uint8)[:, None]])


def puncture_cols(G, cols) -> np.ndarray:
    """Delete the given columns."""
    return np.delete(gf2(G), list(cols), axis=1)


def shorten(G, col: int) -> np.ndarray:
    """[n,k] -> [n-1,k-1]: keep codewords that are 0 at `col`, then drop the column."""
    G = gf2(G).copy()
    rows = np.flatnonzero(G[:, col])
    if rows.size == 0:
        return np.delete(G, col, axis=1)
    p = int(rows[0])
    for r in rows[1:]:
        G[r] ^= G[p]
    return np.delete(np.delete(G, p, axis=0), col, axis=1)


def nullspace(A: np.ndarray) -> np.ndarray:
    """Basis (rows) of {x : A x = 0} over GF(2)."""
    R, piv = rref(A)
    K = A.shape[1]
    free = [c for c in range(K) if c not in set(piv)]
    out = []
    for f in free:
        x = np.zeros(K, dtype=np.uint8)
        x[f] = 1
        for r, c in enumerate(piv):
            x[c] = R[r, f]
        out.append(x)
    return np.array(out, dtype=np.uint8).reshape(len(out), K)


def solve(A, b):
    """One solution x of A x = b over GF(2) (A is r x c, b has length r), or None if the system is inconsistent."""
    A = gf2(A)
    R, piv = rref(np.hstack([A, gf2(b).reshape(-1, 1)]))
    c = A.shape[1]
    if c in piv:
        return None
    x = np.zeros(c, dtype=np.uint8)
    for r, p_ in enumerate(piv):
        x[p_] = R[r, c]
    return x


def dual(G) -> np.ndarray:
    """Generator matrix of the dual code (n-k, n): all vectors orthogonal to every row of G."""
    return nullspace(G)


__all__ = ["SCORE_BASE", "ENGINE_MAX_K", "Cand", "Budget", "gf2", "rref", "rank", "basis", "rowspace_key", "valid",
           "random_code", "divisors", "griesmer_max_d", "extend_parity", "puncture_cols", "shorten", "nullspace", "dual", "solve"]
