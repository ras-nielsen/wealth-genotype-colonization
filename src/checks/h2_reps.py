"""Apparent SNP heritability check (App. B): simulated h2_SNP = Corr(w, pi_hat)^2 with the
genotype-based ancestry predictor, L = 500, N = 20,000, rho = 0.95, F_ST,0 = 0.01, against
Eq. (h2): lambda^{2t} / (4 (V_pi,t + sigma_e^2)), sigma_e^2 = (2 - F)/(8 L F).
The simulation is the Fig. chi_h2 block of analytic_figures.py copied verbatim into a function
(analytic_figures.py runs its figures on import), so seed 11 reproduces the figure's points;
seeds 12-40 are the extra replicates (30 in all). Output: h2_reps.txt
Run: python run_all.py --only h2_reps (or from src/: python checks/h2_reps.py)
"""
import numpy as np
import os
from multiprocessing import Pool

OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))), "h2_reps.txt")
rho4, F4, T4 = 0.95, 0.01, 125   # comparison only needs h2 > 0.01 (t <= 100)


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


def run(seed):
    r4 = np.random.default_rng(seed)
    n_p = 10000; N4 = 2 * n_p; L4 = 500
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
    return seed, simh2


if __name__ == "__main__":
    seeds = tuple(range(11, 41))
    res = {}
    with open(OUT, "w") as fo, Pool(int(os.environ.get("N_CORES", min(8, os.cpu_count())))) as pool:
        fo.write("seed t sim_h2 theory ratio\n")
        for seed, d in pool.imap_unordered(run, seeds):
            res[seed] = d
            for t, v in d.items():
                fo.write(f"{seed} {t} {v:.6g} {h2L(500, t):.6g} {v/h2L(500, t):.4f}\n")
            fo.flush()
        ts = sorted(res[11])
        fo.write(f"\nt  theory  sim_mean  se  ratio_mean  ratio_se  (n = {len(seeds)} seeds)\n")
        for t in ts:
            th = h2L(500, t); v = np.array([res[s][t] for s in seeds])
            se = v.std(ddof=1) / np.sqrt(len(v)); fo.write(f"{t} {th:.5f} {v.mean():.5f} {se:.5f} {v.mean()/th:.3f} {se/th:.3f}\n")
        ok = [t for t in ts if h2L(500, t) > 0.01]
        dev_mean = max(abs(np.mean([res[s][t] for s in seeds]) / h2L(500, t) - 1) for t in ok)
        dev_each = max(abs(res[s][t] / h2L(500, t) - 1) for t in ok for s in seeds)
        fo.write(f"\nwhile theory h2 > 0.01 (t = {ok}): max |sim/theory - 1| = {100*dev_mean:.1f}% "
                 f"(mean of {len(seeds)} seeds), {100*dev_each:.1f}% (any single seed)\n")
    print(open(OUT).read())
