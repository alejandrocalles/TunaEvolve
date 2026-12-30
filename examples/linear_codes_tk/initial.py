import traceback

import numpy as np

import lc_toolkit as tk


# EVOLVE-BLOCK-START
def search(n, k, budget, rng, tk):
    """Return a (k, n) 0/1 numpy array of rank k with the largest possible minimum distance.

    `budget` is a tk.Budget (wall clock); give each stage its own slice so no stage starves the others.
    `rng` is a numpy Generator.  `tk` is the toolkit.  Score = exact (d, then fewer words of weight d).
    """
    # Stage 1: race the seed families.  tk.run_lanes gives every lane its own slice (weights below), catches crashes,
    # validates and exact-scores whatever a lane returns, and reports what each lane achieved.
    def qc_lane(b):
        out = []
        ms = [m for m in tk.divisors(n) if m % 2 == 1 and m >= 3 and n // m <= 8]
        for i, m in enumerate(ms):
            out += tk.qc_codes(n, k, m, b.slice(1.0 / (len(ms) - i)), rng, keep=4, gens=max(1, -(-k // m)))
        return out

    lanes = [
        ("qc", 2.0, qc_lane),
        ("parent", 3.0, lambda b: tk.parent_codes(n, k, b, rng)),
        ("concat", 0.3, lambda b: tk.concat_codes(n, k, 2, b, rng)),
        ("goppa", 0.3, lambda b: tk.goppa_codes(n, k, b, rng)),
    ]
    pool, _ = tk.run_lanes(lanes, n, k, budget.slice(0.6), rng)
    best = pool[0][1]

    # Stage 2: polish.  The best candidate of each of the two best FAMILIES (not the top two of one family), plus one
    # cold start (a random code annealed from scratch), each on an equal share of what is left.  Needs k <= 24.
    if k <= 24:
        starts, seen = [], set()
        for fam, c in pool:
            if fam not in seen and fam != "random":
                seen.add(fam)
                starts.append((fam, c.G))
            if len(starts) == 2:
                break
        polish = [(f"polish:{fam}", 1.0, lambda b, G=G: [tk.column_search(G, b, rng)]) for fam, G in starts]
        polish.append(("anneal:cold", 1.0, lambda b: [tk.column_search(tk.random_code(n, k, rng), b, rng)]))
        pool2, _ = tk.run_lanes(polish, n, k, budget, rng)
        if pool2[0][1].key > best.key:
            best = pool2[0][1]
    return best.G
# EVOLVE-BLOCK-END


def run_search(seed: int, length: int, dimension: int, budget_seconds: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    try:
        generator = search(length, dimension, tk.Budget(budget_seconds), rng, tk)
    except Exception as error:
        frames = [f"{frame.name}:{frame.lineno} {frame.line}" for frame in traceback.extract_tb(error.__traceback__)[-3:]]
        raise RuntimeError(
            f"search() raised {type(error).__name__}: {error}  [at {' <- '.join(reversed(frames))}]"
        ) from None
    return np.asarray(generator, dtype=np.uint8)
