"""Check of the general mixing-drift equilibrium E[R^2]_inf = 1/N + lambda/(Ne(1-lambda^2)),
Ne = 4N/(2+Vn), for pair offspring-number variance Vn = 2 (multinomial), 4, 6
(Dirichlet-multinomial). rho = 0.5, 0.9; N = 2000; L = 200; 8 seeds each.
Neutral start (no founder differentiation). Output: floor_vn.txt (one line per run,
written as produced) and a summary printed at the end.
Run: python run_all.py --only floor_vn (or from src/: python checks/floor_vn.py)
"""
import sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from newsims import step, mean_r2, offspring_counts, Ne_of, floor_r2, lam

N, L = 2000, 200
OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))), "floor_vn.txt")


def run(args):
    rho, Vn, seed = args
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.3, 0.7, L)
    G = ((rng.random((N, L)) < p0).astype(np.int8) + (rng.random((N, L)) < p0)).astype(np.int8)
    w = (rng.random(N) < 0.5).astype(float)
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    burn, rec = (150, 600) if rho == 0.9 else (50, 400)
    acc = []
    for t in range(burn + rec):
        w, G, _ = step(w, G, None, rho, sig, rng, Vn=Vn)
        if t >= burn:
            acc.append(mean_r2(w, G)[0])
    return rho, Vn, seed, N * np.mean(acc)


if __name__ == "__main__":
    # realised pair-count variance of offspring_counts
    rng = np.random.default_rng(0)
    for Vn in (2, 4, 6):
        c = np.concatenate([offspring_counts(N, np.ones(N // 2), Vn, rng) for _ in range(200)])
        print(f"Vn={Vn}: realised pair-count variance {c.var():.3f}")
    jobs = [(rho, Vn, 500 + k) for rho in (0.5, 0.9) for Vn in (2, 4, 6) for k in range(8)]
    res = []
    with open(OUT, "w") as fo, Pool(int(os.environ.get("N_CORES", min(8, os.cpu_count())))) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r)
            fo.write("rho=%g Vn=%g seed=%d NE[R2]=%.4f\n" % r); fo.flush()
    print("rho Vn  Ne    sim N*E[R^2] (mean +- se)   theory   ratio")
    for rho in (0.5, 0.9):
        for Vn in (2, 4, 6):
            v = np.array([x[3] for x in res if x[0] == rho and x[1] == Vn])
            th = N * floor_r2(N, rho, Ne_of(N, Vn))
            print(f"{rho} {Vn}  {Ne_of(N, Vn):.0f}  {v.mean():.2f} +- {v.std(ddof=1)/np.sqrt(len(v)):.2f}"
                  f"   {th:.2f}   {v.mean()/th:.3f}")
