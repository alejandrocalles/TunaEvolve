"""lc_score: the ONE exact scorer.  Everything in the toolkit is judged by the exact (d, A_d), never by a proxy.

`exact` / `exact_batch` / `spectrum` / `weight_vector` call the Gray-code enumerator compiled with numba (fast_weight.py,
k <= 26), with optional early abort.  Message u (an int, bit i = coefficient of row i) maps to the codeword whose
weight is the number of columns c with parity(u & c) = 1, where column c is the int with bit i = G[i, col].
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

import fast_weight
from lc_core import ENGINE_MAX_K, Cand, gf2


def cols_to_ints(G) -> np.ndarray:
    G = gf2(G)
    k = G.shape[0]
    return (G.astype(np.int64) << np.arange(k, dtype=np.int64)[:, None]).sum(axis=0)


def ints_to_cols(cols, k: int) -> np.ndarray:
    cols = np.asarray(cols, dtype=np.int64)
    return ((cols[None, :] >> np.arange(k)[:, None]) & 1).astype(np.uint8)


def parity(x):
    """Parity of the bits of each uint32 in x (int16 result)."""
    x = x ^ (x >> 16)
    x = x ^ (x >> 8)
    x = x ^ (x >> 4)
    x = x ^ (x >> 2)
    x = x ^ (x >> 1)
    return (x & 1).astype(np.int16)


def parity_table(c: int, k: int) -> np.ndarray:
    """uint8 vector over all 2**k messages u: parity(u & c)."""
    P = np.zeros(1, dtype=np.uint8)
    for j in range(k):
        P = np.concatenate((P, P ^ ((c >> j) & 1)))
    return P


def weights_from_cols(cols, k: int) -> np.ndarray:
    return fast_weight.weight_vector(ints_to_cols(cols, k))


def weight_vector(G) -> np.ndarray:
    """int16 vector: weight of the codeword of every message 0..2**k-1 (k <= 24)."""
    G = gf2(G)
    if G.shape[0] > ENGINE_MAX_K:
        raise ValueError(f"weight_vector supports k <= {ENGINE_MAX_K}")
    return weights_from_cols(cols_to_ints(G), G.shape[0])


def low_words(G, max_weight: int):
    """All nonzero codewords of weight <= max_weight (k <= 24): (messages as ints, their weights).  Use encode() for the words."""
    w = weight_vector(G)
    idx = np.flatnonzero(w <= max_weight)
    idx = idx[idx > 0]
    return idx.astype(np.int64), w[idx]


def encode(G, messages) -> np.ndarray:
    """Codewords (len(messages), n) for messages given as ints (bit i = coefficient of row i)."""
    G = gf2(G)
    u = (np.asarray(messages, dtype=np.int64)[:, None] >> np.arange(G.shape[0])) & 1
    return ((u @ G.astype(np.int64)) & 1).astype(np.uint8)


def exact(G, abort_below: Optional[int] = None):
    """Exact (d, A_d).  With abort_below=T, returns (w, -1) as soon as a word of weight w < T is found."""
    return fast_weight.min_distance(gf2(G), abort_below=abort_below)


def exact_batch(mats, abort_below: Optional[int] = None):
    """(d array, A_d array) for a (B,k,n) stack; A_d = -1 where aborted.  One thread per matrix."""
    return fast_weight.min_distance_batch(np.asarray(mats, dtype=np.uint8), abort_below=abort_below)


def spectrum(G) -> List[int]:
    """Exact weight distribution [A_0 .. A_n]."""
    return fast_weight.weight_distribution(gf2(G))


def key(G):
    """Exact lexicographic key (d, -A_d, -A_{d+1}); bigger is better."""
    s = spectrum(G)
    d = next(i for i in range(1, len(s)) if s[i] > 0)
    return (d, -s[d], -(s[d + 1] if d + 1 < len(s) else 0))


def scored(G) -> Cand:
    """Exact Cand (d, A_d, G) of a generator matrix."""
    d, a = exact(G)
    return Cand(int(d), int(a), gf2(G))


__all__ = ["cols_to_ints", "ints_to_cols", "parity", "parity_table", "weights_from_cols", "weight_vector", "low_words", "encode", "exact",
           "exact_batch", "spectrum", "key", "scored"]
