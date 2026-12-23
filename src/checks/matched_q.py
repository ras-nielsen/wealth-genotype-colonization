"""Finite-N correction to the covariance recursion (App. C, "Finite-population correction").
(1) q = mean over rank-matched pairs of (w1 - wbar)(w2 - wbar)/Var(w) (wbar, Var(w): whole
    population, N divisor), pools = random halves sorted by wealth; also the Pearson correlation
    of the two sorted pools. Gaussian wealth and the model's equilibrium wealth (rho = 0.9,
    engine newsims.step, wealth only, V* = 1/4). N = 1000, 2000, 10000.
(2) AR(1) coefficient of the per-locus covariance c_l,t = Cov(w, g_l) (N divisor) at
    N = 2000, rho = 0.9, L = 200, no founder differentiation, p0 ~ U(0.3, 0.7), V_n = 2:
    b_hat = sum c_t c_{t+1} / sum c_t^2 over loci and 3000 recorded generations, 8 seeds.
(3) Effect of b < lambda on the floor at N = 2000, 10^4.
Output: matched_q.txt.  Run: python run_all.py --only matched_q (or from src/: python checks/matched_q.py)
"""
import sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from newsims import step, lam

RHO = 0.9
OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))), "matched_q.txt")


def q_pear(w, rng):
    N = len(w); M = N // 2
    p = rng.permutation(N)
    A = np.sort(w[p[:M]]); B = np.sort(w[p[M:]])
    q = np.mean((A - w.mean()) * (B - w.mean())) / w.var()
    return q, np.corrcoef(A, B)[0, 1]


def q_job(args):
    N, dist, seed = args
    rng = np.random.default_rng(seed)
    if dist == "gauss":
        return [q_pear(rng.standard_normal(N), rng) for _ in range(20)]
    w = 0.5 * rng.standard_normal(N)
    sig = np.sqrt(0.25 * (1 - RHO) / 2)
    res = []
    for t in range(350):
        w, _, _ = step(w, None, None, RHO, sig, rng)
        if t >= 150 and t % 10 == 0:
            res.append(q_pear(w, rng))
    return res


def ar_job(seed, N=2000, L=200, burn=200, rec=3000):
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.3, 0.7, L)
    G = ((rng.random((N, L)) < p0).astype(np.int8) + (rng.random((N, L)) < p0)).astype(np.int8)
    w = 0.5 * rng.standard_normal(N)
    sig = np.sqrt(0.25 * (1 - RHO) / 2)
    num = den = 0.0; numr = denr = 0.0
    cprev = rprev = None
    for t in range(burn + rec + 1):
        w, G, _ = step(w, G, None, RHO, sig, rng)
        if t >= burn:
            wc = w - w.mean()
            c = wc @ (G - G.mean(0)) / N
            vg = G.var(0)
            r = np.where(vg > 0, c / np.sqrt(w.var() * np.where(vg > 0, vg, 1)), 0.0)
            if cprev is not None:
                num += (cprev * c).sum(); den += (cprev ** 2).sum()
                numr += (rprev * r).sum(); denr += (rprev ** 2).sum()
            cprev, rprev = c, r
    return seed, num / den, numr / denr


if __name__ == "__main__":
    fo = open(OUT, "w")
    def say(s):
        print(s, flush=True); fo.write(s + "\n"); fo.flush()
    say("q = mean_matched (w1-wbar)(w2-wbar)/Var(w); pear = Pearson corr of sorted pools; "
        "mean +- s.e. over independent draws; b = (1 + rho q)/2 at rho = 0.9")
    qres = {}
    with Pool(int(os.environ.get("N_CORES", min(8, os.cpu_count())))) as pool:
        for N in (1000, 2000, 10000):
            for dist in ("gauss", "eq_rho0.9"):
                jobs = [(N, dist, 1000 * N + 17 * k + (dist == "gauss")) for k in range(40)]
                r = np.array([x for lst in pool.map(q_job, jobs) for x in lst])
                q, pe = r[:, 0], r[:, 1]
                se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
                qres[(N, dist)] = q.mean()
                say(f"N={N:5d} {dist:10s} n={len(q)}: q={q.mean():.6f}+-{se(q):.6f} N(1-q)={N*(1-q.mean()):.2f}+-{N*se(q):.2f}"
                    f" | pear={pe.mean():.6f} N(1-pear)={N*(1-pe.mean()):.2f}+-{N*se(pe):.2f}"
                    f" | b=(1+rho q)/2={(1+RHO*q.mean())/2:.5f}")
        say("\nAR(1) fit, N=2000 rho=0.9 L=200, 3000 recorded gens per seed (after 200 burn-in)")
        ar = []
        for sd, b, br in pool.imap_unordered(ar_job, range(700, 708)):
            ar.append((b, br)); say(f"seed {sd}: b_hat(cov)={b:.5f}  b_hat(corr)={br:.5f}")
    ar = np.array(ar)
    q2 = qres[(2000, "eq_rho0.9")]
    b1 = (1 + RHO * q2) / 2
    say(f"mean b_hat(cov) = {ar[:,0].mean():.5f} +- {ar[:,0].std(ddof=1)/np.sqrt(len(ar)):.5f}; "
        f"b_hat(corr) = {ar[:,1].mean():.5f} +- {ar[:,1].std(ddof=1)/np.sqrt(len(ar)):.5f}")
    say(f"prediction (1+rho q)/2 = {b1:.5f}; times (1-1/N) = {b1*(1-1/2000):.5f}; lambda = {lam(RHO):.5f}")

    say("\nEffect on the floor (rho=0.9, Ne=N): relatives term T = lambda/(Ne(1-b^2)) vs lambda/(Ne(1-lambda^2))")
    say("  variant A: floor = 1/N + T;  variant B: floor = [(1-lambda^2)/N + lambda/Ne]/(1-b^2)")
    L = lam(RHO)
    for N in (2000, 10000):
        for lab, b in (("b=(1+rho q)/2", (1 + RHO * qres[(N, "eq_rho0.9")]) / 2),
                       ("b=(1+rho q)/2*(1-1/N)", (1 + RHO * qres[(N, "eq_rho0.9")]) / 2 * (1 - 1 / N))):
            T0 = L / (N * (1 - L ** 2)); T1 = L / (N * (1 - b ** 2))
            F0 = 1 / N + T0; FA = 1 / N + T1
            FB = ((1 - L ** 2) / N + L / N) / (1 - b ** 2)
            say(f"N={N:5d} {lab:24s} b={b:.5f}: relatives term lowered {100*(1-T1/T0):.2f}%; "
                f"floor lowered {100*(1-FA/F0):.2f}% (A), {100*(1-FB/F0):.2f}% (B); N*floor {N*F0:.2f} -> {N*FA:.2f} (A)")
    fo.close()
