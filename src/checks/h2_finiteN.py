"""Apparent SNP heritability in a finite population (Fig. chi_h2, right): simulated
h2_SNP = Corr(w, pi_hat)^2 with the genotype-based ancestry predictor, rho = 0.95, F_ST,0 = 0.01,
for N = 10,000 (L = 500 and 2,000) and the figure's N = 20,000 (L = 500), against the
infinite-population Eq. (h2). Same simulation as the Fig. chi_h2 block of analytic_figures.py
(population size N = 2 n_p and L made arguments). Output: h2_finiteN.txt (written as results arrive).
Run from src/: python checks/h2_finiteN.py
"""
import numpy as np
import os
from multiprocessing import Pool

OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))), "h2_finiteN.txt")
rho4, F4, T4 = 0.95, 0.01, 400


def lam(rho):
    return (1 + rho) / 2

def Vpi_t(rho, t):  # as analytic_figures.py
    t = np.asarray(t, float)
    L2 = lam(rho) ** 2
    d = rho ** 2 + 2 * rho - 1
    A = rho / (2 * d)
    return A * L2 ** t + (0.25 - A) * 0.5 ** t

def h2L(L_, tt):  # as analytic_figures.py
    s2 = (2 - F4) / (8 * L_ * F4)
    return lam(rho4) ** (2 * tt) / (4 * (Vpi_t(rho4, tt) + s2))


def run(args):
    n_p, L4, seed = args
    r4 = np.random.default_rng(seed)
    N4 = 2 * n_p
    w4 = np.repeat([0.0, 1.0], N4 // 2); pi4 = w4.copy()
    idx4 = r4.permutation(N4); w4, pi4 = w4[idx4], pi4[idx4]
    sig4 = np.sqrt(0.25 * (1 - rho4) / 2)
    pb4 = r4.uniform(0.3, 0.7, L4); sg4 = r4.choice([-1.0, 1.0], L4)
    dl4 = sg4 * np.sqrt(4 * pb4 * (1 - pb4) * F4 / (2 - F4))
    pA4, pB4 = pb4 - dl4 / 2, pb4 + dl4 / 2
    G4 = np.zeros((N4, L4), np.int8)
    for _ in range(2):
        G4 += (r4.random((N4, L4)) < np.where((pi4 > 0.5)[:, None], pB4, pA4))
    simh2 = {}
    for tt in range(T4 + 1):
        if tt % 25 == 0:
            ph = (G4 - 2 * pA4) @ dl4 / (2 * (dl4 ** 2).sum())
            simh2[tt] = np.corrcoef(w4, ph)[0, 1] ** 2
        if tt == T4:
            break
        perm = r4.permutation(N4)
        moms = perm[:n_p][np.argsort(w4[perm[:n_p]], kind="stable")]
        dads = perm[n_p:][np.argsort(w4[perm[n_p:]], kind="stable")]
        k4 = int(round(rho4 * n_p)); msk = np.zeros(n_p, bool)
        msk[r4.choice(n_p, k4, replace=False)] = True
        mi = np.empty(n_p, int); di = np.empty(n_p, int)
        mi[msk], di[msk] = moms[msk], dads[msk]
        mi[~msk] = moms[~msk]; di[~msk] = r4.permutation(dads[~msk])
        par4 = np.repeat(np.arange(n_p), r4.multinomial(N4, np.full(n_p, 1 / n_p)))  # Vn = 2
        pm4, pf4 = mi[par4], di[par4]
        w4 = (w4[pm4] + w4[pf4]) / 2 + sig4 * r4.standard_normal(N4)
        pi4 = (pi4[pm4] + pi4[pf4]) / 2
        G4 = ((r4.random((N4, L4)) < G4[pm4] / 2).astype(np.int8)
              + (r4.random((N4, L4)) < G4[pf4] / 2).astype(np.int8))
    return n_p, L4, seed, simh2


if __name__ == "__main__":
    nseed = int(os.environ.get("N_SEEDS", 10))
    jobs = [(n_p, L, 100 + s) for (n_p, L) in [(5000, 500), (5000, 2000), (10000, 500)] for s in range(nseed)]
    res = {}
    with open(OUT, "w") as fo, Pool(int(os.environ.get("N_CORES", min(8, os.cpu_count())))) as pool:
        fo.write("N L seed t sim_h2 theory_infinite\n")
        for n_p, L, seed, d in pool.imap_unordered(run, jobs):
            res.setdefault((2 * n_p, L), []).append(d)
            for t, v in d.items():
                fo.write(f"{2*n_p} {L} {seed} {t} {v:.6g} {h2L(L, t):.6g}\n")
            fo.flush()
        fo.write(f"\nSummary: mean (se) over {nseed} seeds vs infinite-population Eq. (h2)\n")
        fo.write("N L t theory sim_mean sim_se\n")
        for (N, L) in sorted(res):
            ds = res[(N, L)]
            for t in sorted(ds[0]):
                v = np.array([d[t] for d in ds])
                fo.write(f"{N} {L} {t} {h2L(L, t):.4g} {v.mean():.4g} {v.std(ddof=1)/np.sqrt(len(v)):.2g}\n")
    print("done")
