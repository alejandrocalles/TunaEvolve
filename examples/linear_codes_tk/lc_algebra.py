"""lc_algebra: polynomials over GF(2) (Python ints, bit j = coefficient of x^j) and tables for GF(2^s)."""

from __future__ import annotations

import numpy as np

from lc_core import nullspace


# ----------------------------------------------------------------------------
# GF(2)[x]
# ----------------------------------------------------------------------------

def pdeg(a: int) -> int:
    return a.bit_length() - 1


def pmul(a: int, b: int) -> int:
    """Product of two GF(2) polynomials stored as ints (bit i = coefficient of x^i)."""
    r = 0
    while b:
        if b & 1:
            r ^= a
        a <<= 1
        b >>= 1
    return r


def pdivmod(a: int, b: int):
    """(quotient, remainder) of GF(2) polynomials stored as ints."""
    q, db = 0, pdeg(b)
    while a and pdeg(a) >= db:
        s = pdeg(a) - db
        q ^= 1 << s
        a ^= b << s
    return q, a


def pmod(a: int, b: int) -> int:
    return pdivmod(a, b)[1]


def pgcd(a: int, b: int) -> int:
    """Greatest common divisor of two GF(2) polynomials stored as ints."""
    while b:
        a, b = b, pmod(a, b)
    return a


def _pmulmod(a: int, b: int, m: int) -> int:
    return pmod(pmul(a, b), m)


def _rand_poly(rng, nbits: int) -> int:
    return int.from_bytes(rng.bytes((nbits + 7) // 8), "little") & ((1 << nbits) - 1)


def _ddf(f: int):
    out, h, i, fs = [], 0b10, 0, f
    while pdeg(fs) >= 2 * (i + 1):
        i += 1
        h = _pmulmod(h, h, fs)
        g = pgcd(fs, h ^ 0b10)
        if g != 1:
            out.append((g, i))
            fs = pdivmod(fs, g)[0]
            h = pmod(h, fs)
    if pdeg(fs) > 0:
        out.append((fs, pdeg(fs)))
    return out


def _edf(f: int, r: int, rng):
    if pdeg(f) == r:
        return [f]
    while True:
        a = _rand_poly(rng, pdeg(f))
        t, tr = a, a
        for _ in range(r - 1):
            t = _pmulmod(t, t, f)
            tr ^= t
        g = pgcd(f, tr)
        if 0 < pdeg(g) < pdeg(f):
            return _edf(g, r, rng) + _edf(pdivmod(f, g)[0], r, rng)


_FACTOR_CACHE: dict = {}


def factor_xm1(m: int):
    """Irreducible factors of x^m + 1 over GF(2) (m odd), as int polynomials sorted by (degree, value)."""
    if m % 2 == 0:
        raise ValueError("factor_xm1 needs odd m")
    if m not in _FACTOR_CACHE:
        rng = np.random.default_rng(12345)
        facs = []
        for g, r in _ddf((1 << m) | 1):
            facs += _edf(g, r, rng)
        _FACTOR_CACHE[m] = sorted(facs, key=lambda p: (pdeg(p), p))
    return list(_FACTOR_CACHE[m])


def fold_xm1(x: int, m: int) -> int:
    """x mod (x^m + 1)."""
    mask = (1 << m) - 1
    while x >> m:
        x = (x & mask) ^ (x >> m)
    return x


def poly_bits(p: int, m: int) -> np.ndarray:
    nb = (m + 7) // 8
    return np.unpackbits(np.frombuffer(p.to_bytes(nb, "little"), dtype=np.uint8), bitorder="little")[:m]


# ----------------------------------------------------------------------------
# GF(2^s), s = 2..10 (polynomial basis; element = int whose bits are the coefficients)
# ----------------------------------------------------------------------------

_GF_POLY = {2: 0x7, 3: 0xB, 4: 0x13, 5: 0x25, 6: 0x43, 7: 0x89, 8: 0x11D, 9: 0x211, 10: 0x409}


_GF_CACHE: dict = {}


def gf_tables(s: int):
    """(exp, log) tables of GF(2^s) in the polynomial basis (element = int whose bits are the coefficients)."""
    if s not in _GF_CACHE:
        q = 1 << s
        exp = np.zeros(2 * (q - 1), dtype=np.int64)
        log = np.zeros(q, dtype=np.int64)
        x = 1
        for i in range(q - 1):
            exp[i] = x
            log[x] = i
            x <<= 1
            if x & q:
                x ^= _GF_POLY[s]
        exp[q - 1:] = exp[: q - 1]
        _GF_CACHE[s] = (exp, log)
    return _GF_CACHE[s]


def gf_mul(a, b, s: int):
    """Product in GF(2^s) (elementwise on arrays).  Elements are ints 0..2^s-1: bit i = coefficient of alpha^i."""
    exp, log = gf_tables(s)
    a, b = np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)
    return np.where((a == 0) | (b == 0), 0, exp[log[a] + log[b]])


def gf_inv(a, s: int):
    """Inverse in GF(2^s) (elementwise on arrays; a must be nonzero)."""
    exp, log = gf_tables(s)
    a = np.asarray(a, dtype=np.int64)
    return exp[(((1 << s) - 1) - log[a]) % ((1 << s) - 1)]



def gf_eval(coeffs, xs, s: int):
    """Evaluate sum_i coeffs[i] * x^i (coefficients in GF(2^s)) at every point of xs (Horner)."""
    xs = np.asarray(xs, dtype=np.int64)
    acc = np.zeros_like(xs)
    for c in reversed(list(coeffs)):
        acc = gf_mul(acc, xs, s) ^ int(c)
    return acc


def gf_expand(M, s: int) -> np.ndarray:
    """Replace every GF(2^s) entry of the (r, c) matrix M by its s coordinate bits (s consecutive rows): (r*s, c) binary."""
    M = np.asarray(M, dtype=np.int64)
    bits = (M[:, None, :] >> np.arange(s)[None, :, None]) & 1
    return bits.reshape(-1, M.shape[1]).astype(np.uint8)


def subfield_subcode(H, s: int) -> np.ndarray:
    """Generator of the binary code {c in F_2^n : H c = 0 over GF(2^s)}, H an (r, n) matrix over GF(2^s).

    BCH, Goppa and alternant codes are all this construction with different H; dimension >= n - r*s."""
    return nullspace(gf_expand(H, s))


def concatenate(M, s: int, inner=None) -> np.ndarray:
    """Concatenation: GF(2^s) generator M (ks, no) with a binary inner code given by an (s, n_in) generator.

    The default inner code is the simplex code [2^s-1, s, 2^(s-1)].  Returns the (ks*s, no*n_in) binary generator
    (one row per (GF row, basis element))."""
    M = np.asarray(M, dtype=np.int64)
    if inner is None:
        inner = (np.arange(1, 1 << s)[None, :] >> np.arange(s)[:, None]) & 1
    inner = np.asarray(inner, dtype=np.int64)
    ks, no = M.shape
    V = gf_mul(M[:, None, :], (1 << np.arange(s))[None, :, None], s)  # (ks, s, no)
    bits = (V[..., None] >> np.arange(s)) & 1  # (ks, s, no, s)
    return ((bits @ inner) & 1).reshape(ks * s, no * inner.shape[1]).astype(np.uint8)


__all__ = ["gf_eval", "gf_expand", "subfield_subcode", "concatenate", "pdeg", "pmul", "pdivmod", "pmod", "pgcd", "factor_xm1", "fold_xm1", "poly_bits", "gf_tables", "gf_mul", "gf_inv"]
