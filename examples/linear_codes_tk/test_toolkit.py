"""Correctness tests for the toolkit against codes with known answers.  Run: python test_toolkit.py"""

import time

import numpy as np

import lc_engine
import lc_toolkit as tk

rng = np.random.default_rng(7)
ok = True


def check(name, cond, info=""):
    global ok
    ok &= bool(cond)
    print(("PASS " if cond else "FAIL ") + name + (f"  [{info}]" if info else ""))


# --- GF(2) basics -----------------------------------------------------------
G = tk.random_code(20, 8, rng)
check("rank of systematic random code", tk.rank(G) == 8)
check("rowspace_key invariant to row ops", tk.rowspace_key(G) == tk.rowspace_key(np.vstack([G[0] ^ G[1], G[1:]])))

# --- polynomial factorisation ----------------------------------------------
check("x^7+1 factors", tk.factor_xm1(7) == [0b11, 0b1011, 0b1101])
for m in (7, 15, 21, 23, 31, 45, 85):
    prod = 1
    for p in tk.factor_xm1(m):
        prod = tk.pmul(prod, p)
    check(f"prod of factors == x^{m}+1", prod == (1 << m) | 1, f"{len(tk.factor_xm1(m))} factors")

# --- exact scorer: exact() vs the weight vector -----------------------------
for (n, k) in ((20, 8), (30, 14), (40, 16)):
    G = tk.random_code(n, k, rng)
    w = tk.weight_vector(G)
    d_np = int(w[1:].min())
    a_np = int((w[1:] == d_np).sum())
    check(f"exact == weight vector [{n},{k}]", tk.exact(G) == (d_np, a_np), f"d={d_np} A={a_np}")
    check(f"spectrum sums to 2^k [{n},{k}]", sum(tk.spectrum(G)) == 2 ** k)
d, a = tk.exact(G, abort_below=1000)
check("abort_below reports aborted", a == -1)

# --- QC / cyclic builders ---------------------------------------------------
b = tk.Budget(5)
c = tk.qc_codes(23, 12, 23, b, rng, keep=3)
check("cyclic [23,12] -> Golay d=7 A_7=253", c and c[0].d == 7 and c[0].a == 253, f"{[(x.d, x.a) for x in c[:3]]}")
check("Golay generator valid", c and tk.valid(c[0].G, 23, 12))
c = tk.qc_codes(7, 4, 7, tk.Budget(2), rng)
check("cyclic [7,4] Hamming d=3", c and c[0].d == 3)
c = tk.qc_codes(15, 7, 15, tk.Budget(2), rng)
check("cyclic [15,7] BCH d=5", c and c[0].d == 5, f"d={c[0].d if c else None}")
c = tk.qc_codes(30, 10, 15, tk.Budget(3), rng, keep=4)
check("QC index 2 [30,10] returns valid codes", c and all(tk.valid(x.G, 30, 10) for x in c), f"best d={c[0].d if c else None}")
check("unreachable degree -> empty", tk.qc_codes(43 * 2, 21, 43, tk.Budget(1), rng) == [])

# --- qc_codes rank hook -----------------------------------------------------
asc = tk.qc_codes(31, 11, 31, tk.Budget(3), rng, keep=6, rank_by=lambda c: (-c.d, c.a))
dflt = tk.qc_codes(31, 11, 31, tk.Budget(3), rng, keep=6)
check("rank hook reverses the ordering (worst d first)", asc and dflt and asc[0].d <= asc[-1].d and asc[0].d < dflt[0].d,
      f"rank=-d: {[c.d for c in asc]} default: {[c.d for c in dflt]}")
check("rank hook keeps valid codes", all(tk.valid(c.G, 31, 11) and tk.exact(c.G) == (c.d, c.a) for c in asc))

# --- engine exactness: incremental weights == fresh exact -------------------
n, k = 24, 12
G0 = tk.random_code(n, k, rng)
cols0 = tk.cols_to_ints(G0)
key_best, cols_best = lc_engine._anneal(cols0, k, tk.Budget(6), rng)
Gb = tk.ints_to_cols(cols_best, k)
d_fresh, a_fresh = tk.exact(Gb)
check("engine best key == fresh exact", (d_fresh, -a_fresh) == key_best, f"engine={key_best} fresh={(d_fresh, -a_fresh)}")
check("engine never worse than start", key_best >= (tk.exact(G0)[0], -tk.exact(G0)[1]))
check("engine output full rank", tk.rank(Gb) == k)
print(f"      [24,12] random start d={tk.exact(G0)[0]} -> annealed d={d_fresh} (Golay would be 8)")

# --- puncture / select_columns ---------------------------------------------
gol = tk.qc_codes(23, 12, 23, tk.Budget(3), rng, keep=1)[0].G
gol24 = tk.extend_parity(gol)
check("extended Golay [24,12,8]", tk.exact(gol24)[0] == 8)
r = tk.select_columns(gol24, 23, tk.Budget(3), rng)
check("puncture 24->23 keeps d=7", r.d == 7 and tk.valid(r.G, 23, 12), f"d={r.d}")
r = tk.select_columns(gol24, 21, tk.Budget(5), rng)
check("puncture 24->21 reaches d=5 (optimal [21,12,5])", r.d == 5 and tk.valid(r.G, 21, 12), f"d={r.d} A={r.a}")
pool = np.hstack([tk.random_code(24, 12, rng), tk.random_code(24, 12, rng)])
r = tk.select_columns(pool, 24, tk.Budget(3), rng)
check("combine two codes via pool, full rank", tk.valid(r.G, 24, 12), f"d={r.d}")

# --- expurgation / construction X ------------------------------------------
sub = tk.expurgate(gol, 11, tk.Budget(6), rng)
check("Golay [23,12,7] -> subcode [23,11,8]", sub.d == 8 and tk.valid(sub.G, 23, 11), f"d={sub.d} A={sub.a}")
ham = tk.qc_codes(7, 4, 7, tk.Budget(2), rng)[0].G
ev = tk.expurgate(ham, 3, tk.Budget(3), rng)
X = tk.construction_x(ham, ev.G, tk.small_code(1, 1))
check("Construction X: Hamming [7,4,3] + even subcode -> [8,4,4]", tk.valid(X, 8, 4) and tk.exact(X)[0] == 4, f"d={tk.exact(X)[0]}")
check("shorten [7,4]->[6,3]", tk.shorten(ham, 0).shape == (3, 6))

# --- GF(2^s), Reed-Muller, concatenation, Goppa ----------------------------
for s in range(2, 11):
    ex, lg = tk.gf_tables(s)
    q = 1 << s
    a = np.arange(1, q)
    check(f"GF(2^{s}) primitive, a*inv(a)=1", len(set(ex[: q - 1].tolist())) == q - 1 and (tk.gf_mul(a, tk.gf_inv(a, s), s) == 1).all())
for s in (2, 3, 4):
    got = tk.concat_codes(63, 12, s, tk.Budget(3), rng)
    check(f"concat_codes s={s} [63,12]: valid, scores exact", bool(got) and all(tk.valid(c.G, 63, 12) and tk.exact(c.G) == (c.d, c.a) for c in got),
          f"d={got[0].d if got else None}")
Gc = tk.concat_codes(30, 8, 2, tk.Budget(2), rng)[0].G
wc = ((((np.arange(1, 256)[:, None] >> np.arange(8)) & 1) @ Gc) % 2).sum(1)
check("concat exact == numpy", (int(wc.min()), int((wc == wc.min()).sum())) == tk.exact(Gc))
gp = tk.goppa_codes(32, 12, tk.Budget(4), rng)
check("Goppa [32,12]: valid and d >= 2t+1 = 9", bool(gp) and tk.valid(gp[0].G, 32, 12) and gp[0].d >= 9, f"d={gp[0].d if gp else None}")

# --- exact best column (Walsh-Hadamard) vs brute force ----------------------
Gs = tk.random_code(20, 9, rng)
c = tk.best_column(Gs)
sc = lambda col: tk.exact(np.hstack([Gs, tk.ints_to_cols([col], 9)]))
brute = max((sc(x)[0], -sc(x)[1]) for x in range(1, 512))
got_key = (sc(c)[0], -sc(c)[1])
check("best_column == brute-force optimum", got_key == brute, f"{got_key} vs {brute}")

# --- operators: augment / derive / param_search / parent_codes --------------
sub11 = tk.expurgate(gol24, 11, tk.Budget(4), rng)
aug = tk.augment(sub11.G, 12, tk.Budget(5), rng)
check("augment [24,11,8] -> [24,12,8]", aug.d == 8 and tk.valid(aug.G, 24, 12), f"d={aug.d}")
dv = tk.derive(gol24, 23, 11, tk.Budget(6), rng)
check("derive [24,12,8] -> [23,11,8]", dv.d == 8 and tk.valid(dv.G, 23, 11), f"d={dv.d}")
dv = tk.derive(gol24, 22, 12, tk.Budget(5), rng)
check("derive [24,12,8] -> [22,12,>=6]", dv.d >= 6 and tk.valid(dv.G, 22, 12), f"d={dv.d}")
x0 = [int(v) for v in rng.integers(1, 1 << 15, 2)]
build = lambda x: tk.qc_generator(15, list(x))
mut = lambda x, rg: [x[0] ^ (1 << int(rg.integers(15))) if rg.random() < 0.5 else x[0], x[1] ^ (1 << int(rg.integers(15)))]
G0 = build(x0)
if tk.rank(G0) == G0.shape[0]:
    r = tk.param_search(build, x0, mut, tk.Budget(2), rng)
    check("param_search never worse than start", r.key >= tk.scored(G0).key, f"{tk.scored(G0).d} -> {r.d}")
pc = tk.parent_codes(40, 16, tk.Budget(10), rng)
check("parent_codes [40,16] valid", bool(pc) and all(tk.valid(c.G, 40, 16) and tk.exact(c.G) == (c.d, c.a) for c in pc), f"d={pc[0].d if pc else None}")

# --- multi-generator QC, plotkin, dual, lengthen, derive ---------------------
mg = tk.qc_codes(45, 20, 15, tk.Budget(3), rng, keep=3, gens=2)
check("qc_codes gens=2 gives k > m codes", bool(mg) and all(tk.valid(c.G, 45, 20) and tk.exact(c.G) == (c.d, c.a) for c in mg),
      f"d={mg[0].d if mg else None}")
check("qc_codes gens=1 is empty when k > m", tk.qc_codes(45, 20, 15, tk.Budget(1), rng) == [])
h8 = tk.qc_codes(7, 4, 7, tk.Budget(2), rng)[0].G
h8 = tk.extend_parity(h8)                                    # [8,4,4]
rm14 = tk.plotkin(h8, np.ones((1, 8), dtype=np.uint8))       # (u|u+v): [16, 5, min(2*4, 8)] = RM(1,4)
check("plotkin [8,4,4] + [8,1,8] -> [16,5,8]", rm14.shape == (5, 16) and tk.exact(rm14)[0] == 8)
check("dual of extended Golay is itself (self-dual)", tk.rank(np.vstack([gol24, tk.dual(gol24)])) == 12 and tk.dual(gol24).shape == (12, 24))
check("lengthen Golay [23,12,7] -> [24,12,8]", tk.lengthen(gol, 24, tk.Budget(2), rng).d == 8)
check("derive can also lengthen: [23,12,7] -> [24,12,8]", tk.derive(gol, 24, 12, tk.Budget(3), rng).d == 8)

# --- primitives for building your own constructions ---------------------------
A = rng.integers(0, 2, (9, 14), dtype=np.uint8)
x0 = rng.integers(0, 2, 14, dtype=np.uint8)
xs = tk.solve(A, (A @ x0) % 2)
check("solve: consistent system", xs is not None and (((A @ xs) % 2) == ((A @ x0) % 2)).all())
check("solve: inconsistent system -> None", tk.solve(np.array([[1, 1], [1, 1]]), np.array([0, 1])) is None)
check("nullspace is the kernel", (((A @ tk.nullspace(A).T) % 2) == 0).all() and len(tk.nullspace(A)) == 14 - tk.rank(A))

mw, ww = tk.low_words(gol24, 8)
check("low_words Golay: 759 octads + 0 below", len(mw) == 759 and (ww == 8).all())
Wd = tk.encode(gol24, mw)
check("encode: words have the reported weights and are codewords", (Wd.sum(1) == ww).all() and tk.rank(np.vstack([gol24, Wd])) == 12)

# GF(2^s): evaluation, subfield subcodes (BCH), concatenation
ex4, _ = tk.gf_tables(4)
a_, b_ = int(ex4[1]), int(ex4[5])
poly = [int(tk.gf_mul(a_, b_, 4)), a_ ^ b_, 1]                         # (x - a)(x - b)
check("gf_eval: roots of (x+a)(x+b)", tk.gf_eval(poly, [a_, b_], 4).tolist() == [0, 0] and tk.gf_eval(poly, [0], 4)[0] == poly[0])
for s, kk, dd in ((3, 4, 3), (4, 11, 3)):                              # Hamming codes
    al = ex4 if s == 4 else tk.gf_tables(3)[0]
    n_ = (1 << s) - 1
    H = np.array([[int(al[i]) for i in range(n_)]])
    Gh = tk.subfield_subcode(H, s)
    check(f"subfield_subcode: Hamming [{n_},{kk},{dd}]", Gh.shape == (kk, n_) and tk.exact(Gh)[0] == dd)
H = np.array([[int(ex4[i]) for i in range(15)], [int(ex4[(3 * i) % 15]) for i in range(15)]])
Gb = tk.subfield_subcode(H, 4)
check("subfield_subcode: narrow-sense BCH [15,7,5]", Gb.shape == (7, 15) and tk.exact(Gb)[0] == 5)
M3 = rng.integers(0, 8, (2, 5))
Gcat = tk.concatenate(M3, 3)
ok_cat = Gcat.shape == (6, 5 * 7)
for msg in range(1, 64):
    a1, a2 = msg & 7, msg >> 3
    outer = tk.gf_mul(a1, M3[0], 3) ^ tk.gf_mul(a2, M3[1], 3)
    bits = ((msg >> np.arange(6)) & 1).astype(np.uint8)
    ok_cat &= int(((bits @ Gcat) % 2).sum()) == 4 * int((outer != 0).sum())   # simplex: every nonzero symbol -> weight 2^(s-1)
check("concatenate: weight = 2^(s-1) * outer Hamming weight", ok_cat)

# symmetry: closure under prescribed coordinate permutations
check("shift_perm blocks", tk.shift_perm(3, 2, 1).tolist() == [1, 2, 0, 4, 5, 3])
Gp = tk.random_code(20, 6, rng)
pm = rng.permutation(20)
check("permute_columns keeps the weight spectrum and inverts", tk.spectrum(tk.permute_columns(Gp, pm)) == tk.spectrum(Gp)
      and (tk.permute_columns(tk.permute_columns(Gp, pm), np.argsort(pm)) == Gp).all())
g7 = np.array([[1, 1, 0, 1, 0, 0, 0]], dtype=np.uint8)                 # 1 + x + x^3
Hc = tk.orbit_span(g7, [tk.shift_perm(7)])
check("orbit_span: cyclic Hamming [7,4,3]", Hc.shape == (4, 7) and tk.exact(Hc)[0] == 3)
g23 = [p for p in tk.factor_xm1(23) if p.bit_length() == 12][0]        # a degree-11 factor of x^23 + 1
Gg = tk.orbit_span(np.array([[(g23 >> i) & 1 for i in range(23)]], dtype=np.uint8), [tk.shift_perm(23)])
check("orbit_span: cyclic [23,12,7] from a degree-11 factor", Gg.shape == (12, 23) and tk.exact(Gg)[0] == 7)
Gq = tk.orbit_span(rng.integers(0, 2, (2, 36), dtype=np.uint8), [tk.shift_perm(9, 4)])
check("orbit_span: closed under the permutation (quasi-cyclic, index 4)",
      tk.rowspace_key(tk.permute_columns(Gq, tk.shift_perm(9, 4))) == tk.rowspace_key(Gq) and tk.rank(Gq) <= 18)

# --- run_lanes: a lane that crashes, returns garbage, repeats itself, or sleeps must not hurt the program --------------
tk.telemetry_reset()
good = tk.random_code(24, 8, rng)


def _boom(b):
    raise RuntimeError("lane exploded")


def _grab(b):
    return [good, np.zeros((3, 3)), tk.random_code(24, 7, rng)]       # a repeat, a wrong shape, a wrong dimension


slices = []
pool, rep = tk.run_lanes([("boom", 1.0, _boom), ("dup", 1.0, _grab), ("again", 1.0, lambda b: (slices.append(b.left()), [good])[1]),
                          ("nothing", 1.0, lambda b: None)], 24, 8, tk.Budget(8), rng)
byname = {r["lane"]: r for r in rep}
check("run_lanes: crash is caught and reported", byname["boom"]["error"] and "exploded" in byname["boom"]["error"] and byname["boom"]["count"] == 0)
check("run_lanes: invalid outputs dropped, duplicates removed",
      byname["dup"]["count"] == 1 and byname["again"]["count"] == 0 and len(pool) == 1 and pool[0][0] == "dup")
check("run_lanes: the pool is scored exactly and telemetry has one line per lane",
      pool[0][1].d == tk.exact(good)[0] and [t["lane"] for t in tk.telemetry()] == ["boom", "dup", "again", "nothing"])
check("run_lanes: unused time rolls forward (3rd of 4 equal lanes gets > 1/4 of 8s)", slices and slices[0] > 2.0, f"{slices[0]:.2f}s" if slices else "")
pool, rep = tk.run_lanes([("boom", 1.0, _boom)], 24, 8, tk.Budget(2), rng)
check("run_lanes: all lanes failing still returns a valid random code", len(pool) == 1 and pool[0][0] == "random" and tk.valid(pool[0][1].G, 24, 8))

# --- feedback helpers: profile, explain, note(info), run_lanes report -------------------------------------------------------
pf = tk.profile(gol24)
check("profile: extended Golay is even, d=8, A_d=759, octads touch all 24 coordinates",
      pf["even"] and pf["d"] == 8 and pf["A_d"] == 759 and pf["touched"] == 24 and pf["max_through_coord"] == 759 * 8 // 24, str(pf))
check("profile: Golay [23,12,7] is not even", not tk.profile(gol)["even"])
tk.telemetry_reset()


def _why(b):
    tk.explain("no factor subset of degree 5")
    return []


_, rep = tk.run_lanes([("quiet", 1.0, _why), ("rand", 3.0, lambda b: [tk.random_code(24, 8, rng)])], 24, 8, tk.Budget(4), rng)
check("run_lanes: explain() text is reported; slice = weight / (weights left) of the time left, so unused time rolls forward",
      rep[0]["why"] == "no factor subset of degree 5" and abs(rep[0]["alloc"] - 1.0) < 0.1 and rep[1]["alloc"] > 3.8 and rep[1]["why"] == "",
      f"alloc {rep[0]['alloc']}/{rep[1]['alloc']}")
tk.note("probe", info="x" * 500)
t_ = tk.telemetry()
check("note: free-text info is kept (capped at 200 chars) next to the run_lanes lines", len(t_) == 3 and t_[-1]["info"] == "x" * 200 and t_[0]["why"])
check("Budget.slice takes a fraction of what is LEFT", abs(tk.Budget(10).slice(0.3).total - 3.0) < 0.05)

# --- throughput on a realistic size ----------------------------------------
n, k = 172, 21
G = tk.random_code(n, k, rng)
t = time.time()
cols = tk.cols_to_ints(G)
tk.weights_from_cols(cols, k)
print(f"      [172,21] weight-vector init: {time.time() - t:.2f}s")
t = time.time()
res = tk.column_search(G, 8, rng)
print(f"      [172,21] 8s column_search: random d={tk.exact(G)[0]} -> d={res.d} A_d={res.a}")
t = time.time()
cs = tk.qc_codes(105, 21, 21, tk.Budget(4), rng, keep=4)
print(f"      qc_codes(105,21,m=21, index 5) 4s: best d={cs[0].d if cs else None}")

print("\nALL PASS" if ok else "\nSOME FAILED")
raise SystemExit(0 if ok else 1)
