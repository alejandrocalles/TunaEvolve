"""lc_families: seed families, i.e. ways to build a candidate code from (n, k) alone.

Each family function returns a list of `Cand` (best first); an empty list means "not applicable to this (n, k)".
  qc_codes       quasi-cyclic / cyclic codes at the target length
  parent_codes   cyclic / BCH-type codes of longer length, cut down to [n, k]
  concat_codes   GF(2^s) quasi-cyclic outer code x simplex inner code
  goppa_codes    random binary Goppa codes
"""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from lc_algebra import (_GF_POLY, _rand_poly, concatenate, factor_xm1, fold_xm1, gf_inv, gf_mul, gf_tables, pdeg, pdivmod,
                        pmul, poly_bits, subfield_subcode)
from lc_core import ENGINE_MAX_K, Budget, Cand, basis, extend_parity, rank
from lc_engine import param_search
from lc_ops import derive, expurgate
from lc_score import exact, exact_batch, scored


def qc_generator(m: int, polys, k: Optional[int] = None) -> np.ndarray:
    """Generator matrix of the QC code spanned by all cyclic shifts of (p_1 | ... | p_l), p_i polynomials mod x^m+1.
    Returns a basis (rank rows); pass k to assert the dimension."""
    arrs = [poly_bits(fold_xm1(int(p), m), m) for p in polys]
    full = np.vstack([np.concatenate([np.roll(a, s) for a in arrs]) for s in range(m)])
    B = basis(full)
    if k is not None and B.shape[0] != k:
        raise ValueError(f"QC code has dimension {B.shape[0]}, not {k}")
    return B


def _subset_sampler(degs, k):
    L = len(degs)
    cnt = [[0] * (k + 1) for _ in range(L + 1)]
    cnt[L][0] = 1
    for i in range(L - 1, -1, -1):
        for t in range(k + 1):
            cnt[i][t] = cnt[i + 1][t] + (cnt[i + 1][t - degs[i]] if t >= degs[i] else 0)

    def draw(rng):
        t, chosen = k, []
        for i in range(L):
            take = cnt[i + 1][t - degs[i]] if t >= degs[i] else 0
            skip = cnt[i + 1][t]
            if take and rng.random() * (take + skip) < take:
                chosen.append(i)
                t -= degs[i]
        return chosen

    def enumerate_all(i=0, t=k):
        if i == L:
            if t == 0:
                yield []
            return
        if cnt[i][t] == 0:
            return
        for rest in enumerate_all(i + 1, t):
            yield rest
        if t >= degs[i]:
            for rest in enumerate_all(i + 1, t - degs[i]):
                yield [i] + rest

    return cnt[0][k], draw, enumerate_all


def qc_codes(n: int, k: int, m: int, budget, rng=None, keep: int = 8, min_d: int = 0, batch: int = 256,
             gens: int = 1, rank_by=None) -> List[Cand]:
    """Sample quasi-cyclic [n,k] codes with circulant size m (m | n, m odd, index l = n/m; m = n is cyclic).

    gens=1 (classic 1-generator code): the check polynomial h is a product of irreducible factors of x^m+1 with
    degree sum k, the first block is g = (x^m+1)/h, the other l-1 blocks are g*f_i with f_i random.
    gens=g>1: the code is the SUM of g such codes (check polynomials h_1..h_g with degree sums k_1+..+k_g = k,
    independent random blocks); this allows k > m and constituent codes of dimension up to g.
    Candidates are scored exactly with early abort against the worst of the `keep` best seen, so most samples are
    rejected in microseconds.  Returns up to `keep` Cand sorted best first ([] if the sizes do not fit).

    rank_by(Cand) -> sortable key replaces the default ranking (d, -A_d).  With rank_by the abort threshold stays at
    min_d (set min_d yourself) and only candidates with d >= min_d are ranked."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    if n % m or m % 2 == 0 or not 1 <= gens <= k:
        return []
    ell = n // m
    facs = factor_xm1(m)
    degs = [pdeg(p) for p in facs]
    xm1 = (1 << m) | 1
    samplers: dict = {}

    def sampler(kj):
        if kj not in samplers:
            samplers[kj] = _subset_sampler(degs, kj)
        return samplers[kj]

    def draw_parts(rg):
        """Dimensions k_1..k_gens (each reachable by some factor subset) that sum to k."""
        if gens == 1:
            return [k] if sampler(k)[0] else None
        for _ in range(50):
            cuts = sorted(int(c) for c in rg.choice(np.arange(1, k), size=gens - 1, replace=False))
            parts = [b - a for a, b in zip([0] + cuts, cuts + [k])]
            if all(sampler(p)[0] for p in parts):
                return parts
        return None

    if draw_parts(rng) is None:
        return []
    exhaustive = gens == 1 and ell == 1 and sampler(k)[0] <= 20000
    subsets = sampler(k)[2]() if exhaustive else None
    rk = rank_by or (lambda c: c.key)
    best: list = []  # (rank key, Cand)
    seen = set()
    thr = max(0, int(min_d))

    def one_generator(chosen, kj):
        h = 1
        for i in chosen:
            h = pmul(h, facs[i])
        g = pdivmod(xm1, h)[0]
        idx = (np.arange(m)[None, :] - np.arange(kj)[:, None]) % m
        blocks = [poly_bits(g, m)[idx]]
        for _ in range(ell - 1):
            blocks.append(poly_bits(fold_xm1(pmul(g, _rand_poly(rng, m)), m), m)[idx])
        return np.hstack(blocks)

    def make(chosen):
        if gens == 1:
            return np.ascontiguousarray(one_generator(chosen, k), dtype=np.uint8)
        parts = draw_parts(rng)
        if parts is None:
            return None
        G = np.ascontiguousarray(np.vstack([one_generator(sampler(p)[1](rng), p) for p in parts]), dtype=np.uint8)
        return G if rank(G) == k else None  # shared factors with too few blocks can lose rank

    done = False
    misses = 0  # consecutive duplicates / failures: the family is (nearly) exhausted
    cur_batch = min(batch, 8)  # small first batches: the early-abort threshold exists after a handful of codes
    while not done and not budget.expired():
        mats = []
        while len(mats) < cur_batch:
            if exhaustive:
                chosen = next(subsets, None)
                if chosen is None:
                    done = True
                    break
            else:
                chosen = sampler(k)[1](rng) if gens == 1 else None
            G = make(chosen)
            kb = G.tobytes() if G is not None else None
            if kb is None or kb in seen:
                misses += 1
                if misses > 3000 or budget.expired():
                    done = True
                    break
                continue
            misses = 0
            seen.add(kb)
            mats.append(G)
        if not mats:
            break
        ds, As = exact_batch(np.stack(mats), abort_below=thr or None)
        for G, d, a in zip(mats, ds, As):
            if a < 0:
                continue
            c = Cand(int(d), int(a), G)
            best.append((rk(c), c))
        best.sort(key=lambda t: t[0], reverse=True)
        best = best[:keep]
        if rank_by is None and len(best) >= keep:
            thr = max(thr, best[-1][1].d)
        cur_batch = min(batch, cur_batch * 2)
    return [c for _, c in best]


def _circ_outer(A, ks: int, no: int) -> np.ndarray:
    """Systematic quasi-cyclic outer generator [I | circ(a_1) | circ(a_2) | ...] truncated to `no` columns."""
    idx = (np.arange(ks)[None, :] - np.arange(ks)[:, None]) % ks
    return np.hstack([np.eye(ks, dtype=np.int64)] + [np.asarray(a)[idx] for a in A])[:, :no]


def concat_codes(n: int, k: int, s: int, budget, rng=None, keep: int = 6, refine: float = 0.5) -> List[Cand]:
    """Concatenated codes: GF(2^s) quasi-cyclic outer code x binary simplex inner code (s=2,3,4); needs n >> k.

    Outer [ceil(n/(q-1)), ceil(k/s)] over GF(q=2^s) built from random circulants, inner simplex code [q-1, s, q/2] (every nonzero symbol has binary weight q/2, so
    d = (q/2) * d_outer).  s=2: GF(4); s=3: GF(8); s=4: GF(16).  Last block is cut to length n.
    After sampling, the best codes are polished with param_search over the GF(q) coefficients (the share `refine`
    of the budget).  Returns up to `keep` Cand (empty if the sizes do not fit)."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    if s not in _GF_POLY or s > 5:
        return []
    q = 1 << s
    ks, no = -(-k // s), -(-n // (q - 1))
    if no <= ks or n < ks * (q - 1):
        return []
    nb = -(-(no - ks) // ks)

    def build(A):
        return np.ascontiguousarray(concatenate(_circ_outer(A, ks, no), s)[:k, :n])

    def mutate(A, rg):
        B = A.copy()
        for _ in range(1 + int(rg.integers(2))):
            B[int(rg.integers(nb)), int(rg.integers(ks))] = int(rg.integers(q))
        return B

    sample_b = budget.slice(1.0 - refine)
    pool: list = []
    thr = 0
    while not sample_b.expired():
        As = [rng.integers(0, q, size=(nb, ks)) for _ in range(64)]
        mats = np.stack([build(A) for A in As])
        ds, aa = exact_batch(mats, abort_below=thr or None)
        for A, G, d, a in zip(As, mats, ds, aa):
            if a >= 0 and d > 0:
                pool.append((Cand(int(d), int(a), G), A))
        pool.sort(key=lambda t: t[0].key, reverse=True)
        pool = pool[: max(keep, 4)]
        if len(pool) >= max(keep, 4):
            thr = max(thr, pool[-1][0].d)
    out = [c for c, _ in pool]
    for i, (c, A) in enumerate(pool[:2]):
        part = budget.slice(1.0 / (2 - i))
        out.append(param_search(build, A, mutate, part, rng))
    out.sort(key=lambda c: c.key, reverse=True)
    return out[:keep]


def goppa_codes(n: int, k: int, budget, rng=None, keep: int = 4) -> List[Cand]:
    """Random binary Goppa codes of length n and dimension k (subcode if needed); about random-code quality.

    Gamma(L, g): L = n random points of GF(2^m), g random monic of degree t without roots in L,
    t = (n-k)//m, so dimension is n - m*t >= k (d >= 2t+1 if g is squarefree).  If dimension > k a subcode is taken
    with expurgate (needs dimension <= 24).  Tries every field size 2^m >= n up to m = 10.  Weak at low rate."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    plans = []
    for m in range(max(3, (n - 1).bit_length()), 11):
        t = (n - k) // m
        K0 = n - m * t
        if t >= 2 and (K0 == k or K0 <= ENGINE_MAX_K):
            plans.append((m, t))
    if not plans:
        return []
    found: list = []
    sample_b = budget.slice(0.6)
    pi = 0
    while not sample_b.expired():
        m, t = plans[pi % len(plans)]
        pi += 1
        q = 1 << m
        exp, log = gf_tables(m)
        L = rng.choice(q, size=n, replace=False)
        g = None
        for _ in range(50):
            coef = rng.integers(0, q, size=t)  # g = x^t + sum coef[i] x^i
            val = np.ones(n, dtype=np.int64)
            for c in coef[::-1]:
                val = gf_mul(val, L, m) ^ int(c)
            if (val != 0).all():
                g = val
                break
        if g is None:
            continue
        ginv = gf_inv(g, m)
        H, p = [], np.ones(n, dtype=np.int64)  # parity checks L_j^i / g(L_j), i < t, over GF(2^m)
        for _ in range(t):
            H.append(gf_mul(p, ginv, m))
            p = gf_mul(p, L, m)
        G = subfield_subcode(np.array(H), m)
        K = G.shape[0]
        if K < k or (K > k and K > ENGINE_MAX_K):
            continue
        d, a = exact(G)
        found.append(Cand(int(d), int(a), G))
        found.sort(key=lambda c: c.key, reverse=True)
        found = found[: max(keep, 2)]
    out = []
    for i, c in enumerate(found[:keep]):
        if c.G.shape[0] > k:
            c = expurgate(c.G, k, budget.slice(1.0 / (min(keep, len(found)) - i)), rng)
        out.append(c)
    out.sort(key=lambda c: c.key, reverse=True)
    return out


def _parent_score(d: int, N: int, n: int) -> float:
    """Predicted quality of a length-N parent with distance d once cut to length n (N >= n): proportional loss d*n/N,
    times a penalty 1 - (N-n)/(2n) because deleting many columns costs more than proportionally (fitted on
    measured parent->child pairs, spread of the coefficient about +-0.3)."""
    return d * n / N * (1.0 - 0.5 * (N - n) / n)


def parent_codes(n: int, k: int, budget, rng=None, keep: int = 2, max_ratio: float = 1.35, extra_k: int = 2,
                 probe: float = 0.3) -> List[Cand]:
    """Cut longer cyclic / BCH-type parents (and their parity extensions) down to [n,k]; works for any n.

    For every odd length L in [n-1, max_ratio*n] and every
    dimension K in [k, k+extra_k] that a cyclic code of length L can have, the best cyclic [L,K] code is probed
    (qc_codes, a `probe` share of the budget); both the code (length L) and its parity extension (length L+1) are
    parents.  Parents are ranked by _parent_score(d, N, n), at most one per L; the best `keep` are turned into [n,k]
    children with derive().  Returns Cand sorted best first (empty if no cyclic parent exists)."""
    budget = Budget.of(budget)
    rng = rng or np.random.default_rng()
    combos = []
    for L in range(max(3, n - 1) | 1, max(n, int(n * max_ratio)) + 1, 2):
        if L <= k:
            continue
        degs = [pdeg(p) for p in factor_xm1(L)]
        for K in range(k, min(k + extra_k, ENGINE_MAX_K) + 1):
            if _subset_sampler(degs, K)[0] > 0:
                combos.append((L, K))
    if not combos:
        return []
    probe_b = budget.slice(probe)
    # pass 1: a short screen of every (L, K); pass 2: re-probe only the leaders for longer (good cyclic codes can be rare)
    screen_b = probe_b.slice(0.4)
    found = {}  # (L, K) -> best cyclic Cand

    def incumbent():
        """Best optimistic parent score over what is known (the parity extension may gain 1 in d)."""
        best_ = 0.0
        for (L_, _), c in found.items():
            if L_ >= n:
                best_ = max(best_, _parent_score(c.d, L_, n))
            best_ = max(best_, _parent_score(c.d + 1, L_ + 1, n))
        return best_

    def probe_one(L, K, part):
        # only codes that could still change the ranking are worth finishing: abort everything below that d
        inc = incumbent()
        thr = 0
        if inc:  # smallest d whose optimistic score reaches the incumbent, minus 1 for slack
            for dd in range(L + 1):
                if (L >= n and _parent_score(dd, L, n) >= inc) or _parent_score(dd + 1, L + 1, n) >= inc:
                    thr = max(0, dd - 1)
                    break
        got = qc_codes(L, K, L, part, rng, keep=1, min_d=thr)
        if got and ((L, K) not in found or got[0].key > found[(L, K)].key):
            found[(L, K)] = got[0]

    def rank_parents():
        ps = []
        for (L, K), c in found.items():
            for N, cc in ((L, c), (L + 1, None)):
                if N >= n:
                    ps.append((N, L, K, c if cc is not None else None))
        out_ = []
        for N, L, K, c in ps:
            cc = c if c is not None else scored(extend_parity(found[(L, K)].G))
            out_.append((_parent_score(cc.d, N, n), -K, L, cc))
        out_.sort(key=lambda t: t[:2], reverse=True)
        return out_

    combos.sort(reverse=True)  # long parents first: they set the incumbent that prunes the rest
    for i, (L, K) in enumerate(combos):
        probe_one(L, K, screen_b.slice(1.0 / (len(combos) - i)))
    leaders, seen_l = [], set()
    for t in rank_parents():
        if (t[2], -t[1]) not in seen_l:
            seen_l.add((t[2], -t[1]))
            leaders.append((t[2], -t[1]))
        if len(leaders) == 6:
            break
    for i, (L, K) in enumerate(leaders):
        probe_one(L, K, probe_b.slice(1.0 / (len(leaders) - i)))
    top, used = [], set()
    for t in rank_parents():
        if t[2] not in used:
            used.add(t[2])
            top.append(t)
        if len(top) == keep:
            break
    out = []
    wts = [4.0, 1.0, 1.0, 1.0, 1.0][: len(top)]  # the best-ranked parent gets most of the time (it needs ~10 s at n~200)
    for i, t in enumerate(top):
        out.append(derive(t[3].G, n, k, budget.slice(wts[i] / sum(wts[i:])), rng))
    out.sort(key=lambda c: c.key, reverse=True)
    return out


__all__ = ["qc_generator", "qc_codes", "parent_codes", "concat_codes", "goppa_codes"]
