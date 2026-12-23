"""Long-run stationarity of the mixing-drift equilibrium: N*E[R^2] over 1,200 generations after a 100-
generation burn-in. Engine newsims.step, N = 2000, rho = 0.9, V_n = 2, L = 200,
neutral start (p0 ~ U(0.3, 0.7), wealth ~ Bernoulli(1/2), V* = 1/4), 16 seeds.
Per seed: mean of N*mean_r2 over generations 101-1300 and OLS slope of N*mean_r2 on
generation (per 1000 generations); then mean +- s.e. over seeds. Also means in 200-gen blocks.
Output: floor_trend.txt.  Run: python run_all.py --only floor_trend (or from src/: python checks/floor_trend.py)
"""
import sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from newsims import step, mean_r2, floor_r2

N, L, RHO, BURN, REC = 2000, 200, 0.9, 100, 1200
OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))), "floor_trend.txt")


def run(seed):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.3, 0.7, L)
    G = ((rng.random((N, L)) < p0).astype(np.int8) + (rng.random((N, L)) < p0)).astype(np.int8)
    w = (rng.random(N) < 0.5).astype(float)
    sig = np.sqrt(0.25 * (1 - RHO) / 2)
    x = []
    for t in range(BURN + REC):
        w, G, _ = step(w, G, None, RHO, sig, rng)
        if t >= BURN:
            x.append(N * mean_r2(w, G)[0])
    x = np.array(x); g = np.arange(BURN + 1, BURN + REC + 1)
    slope = np.polyfit(g, x, 1)[0] * 1000
    return seed, x.mean(), slope, x.reshape(6, 200).mean(1)


if __name__ == "__main__":
    res = []
    with open(OUT, "w") as fo, Pool(int(os.environ.get("N_CORES", min(8, os.cpu_count())))) as pool:
        for r in pool.imap_unordered(run, range(1200, 1216)):
            res.append(r)
            fo.write(f"seed={r[0]} mean N*E[R2]={r[1]:.3f} slope/1000gen={r[2]:.3f} blocks={np.round(r[3], 2).tolist()}\n"); fo.flush()
        m = np.array([r[1] for r in res]); s = np.array([r[2] for r in res]); B = np.array([r[3] for r in res])
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
        fo.write(f"\nN*E[R^2], gens {BURN+1}-{BURN+REC}: {m.mean():.3f} +- {se(m):.3f} (theory {N*floor_r2(N, RHO, N):.3f})\n")
        fo.write(f"slope per 1000 generations: {s.mean():.3f} +- {se(s):.3f}\n")
        fo.write("200-gen block means (gens 101-300, ..., 1101-1300): "
                 + ", ".join(f"{B[:, j].mean():.2f}+-{se(B[:, j]):.2f}" for j in range(6)) + "\n")
    print(open(OUT).read())
