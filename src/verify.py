"""GWAS inflation at the mixing-drift equilibrium (Appendix C, "Association statistics"):
rho = 0.9, N = 2000, Vn = 2 (Ne = N), four replicates; random subsample n = 1000;
E[chi2] vs 1 + n*lambda/(Ne(1-lambda^2)) (the 1/N chance term cancels).
Also prints N*E[R^2] for the same runs. Uses the engine in newsims.py. Run time about 1 min.
"""
import os
import numpy as np
from newsims import step, lam, floor_r2, Ne_of


def mean_r2_seg(w, G):
    vg = G.var(0); seg = vg > 0
    wc = w - w.mean()
    cov = wc @ (G[:, seg] - G[:, seg].mean(0)) / len(w)
    return (cov ** 2 / (w.var() * vg[seg])).mean()


def run_floor(N, rho, L, burn, rec, seed, gwas_n=None):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.3, 0.7, L)
    G = ((rng.random((N, L)) < p0).astype(np.int8)
         + (rng.random((N, L)) < p0)).astype(np.int8)
    w = (rng.random(N) < 0.5).astype(float)
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    acc, chi = [], []
    for t in range(burn + rec):
        w, G, _ = step(w, G, None, rho, sig, rng)
        if t >= burn:
            acc.append(mean_r2_seg(w, G))
            if gwas_n and (t - burn) % 4 == 0:
                idx = rng.choice(N, gwas_n, replace=False)
                ws, Gs = w[idx], G[idx]
                vg = Gs.var(0); seg = vg > 0
                wc = ws - ws.mean()
                cov = wc @ (Gs[:, seg] - Gs[:, seg].mean(0)) / gwas_n
                r2 = cov ** 2 / (ws.var() * vg[seg])
                chi.append((gwas_n * r2 / (1 - r2)).mean())
    return np.mean(acc), (np.mean(chi) if chi else None)


if __name__ == "__main__":
    N, L, n = 2000, 128, 1000
    Ne = Ne_of(N, 2)
    print("=== mixing-drift equilibrium N*E[R^2] and GWAS E[chi2] (Vn = 2, Ne = N) ===")
    for rho in [0.9]:
        burn = 200 if rho == 0.9 else 60
        vals, chis = [], []
        for sd in range(4):
            v, c = run_floor(N, rho, L, burn, 400, 100 + sd,
                             gwas_n=n if rho == 0.9 else None)
            vals.append(N * v)
            if c is not None:
                chis.append(c)
        m, se = np.mean(vals), np.std(vals, ddof=1) / 2
        print(f"rho={rho}: N*E[R^2] = {m:.3f} +- {se:.3f}; "
              f"theory {N * floor_r2(N, rho, Ne):.3f}")
        if chis:
            cm, cse = np.mean(chis), np.std(chis, ddof=1) / 2
            th = 1 + n * lam(rho) / (Ne * (1 - lam(rho) ** 2))
            print(f"   GWAS n={n}: E[chi2] = {cm:.3f} +- {cse:.3f}; theory {th:.3f}")
