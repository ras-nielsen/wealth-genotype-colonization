"""App. H: squared correlation of polygenic scores with wealth after an equal merger, with and without ancestry
adjustment in the GWAS (N = 10^4, V_n = 2, rank matching; rho = 0.8, F = 0.05 and rho = 0.95, F = 0.01; 10 replicates).

Two populations (A and B) are run from the same founder allele frequencies with independent randomness. At each
checkpoint: marginal GWAS of wealth on each of the L_pgs score markers in a training sample of n individuals of A,
unadjusted ("none") or with pi_hat from the L_anc further markers as covariate ("anc"), weights
u_l = delta_l / (2 pbar_l qbar_l); PGS = sum_l beta_hat_l (g_l - mean_train); R^2 = squared correlation of PGS and
wealth in the other n individuals of A (R2_same) and in n random individuals of B (R2_diff).
Output: RESULTS_DIR/pgs_sim.txt."""
import numpy as np
import os
import time
from multiprocessing import Pool

OUTDIR = os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(OUTDIR, "pgs_sim.txt")

# scenarios: name, rho, F, N, L_pgs, L_anc, n (train = test size), times, reps
SCEN = [
    ("A", 0.80, 0.05, 10000, 1000, 100, 5000, [2, 5, 10, 15, 20, 40], 10),
    ("B", 0.95, 0.01, 10000, 1000, 200, 5000, [2, 5, 10, 20, 40], 10),
]


def init_pop(r, N, pA, pB):
    w = np.repeat([0.0, 1.0], N // 2); pi = w.copy()
    idx = r.permutation(N); w, pi = w[idx], pi[idx]
    L = len(pA)
    G = np.zeros((N, L), np.int8)
    for _ in range(2):
        G += (r.random((N, L)) < np.where((pi > 0.5)[:, None], pB, pA))
    return w, pi, G


def step(r, w, pi, G, rho, sig):
    """One generation (rank-matching mixture pairing, multinomial offspring numbers, Mendelian transmission)."""
    N = len(w); n_p = N // 2
    perm = r.permutation(N)
    moms = perm[:n_p][np.argsort(w[perm[:n_p]], kind="stable")]
    dads = perm[n_p:][np.argsort(w[perm[n_p:]], kind="stable")]
    k = int(round(rho * n_p)); msk = np.zeros(n_p, bool)
    msk[r.choice(n_p, k, replace=False)] = True
    mi = np.empty(n_p, int); di = np.empty(n_p, int)
    mi[msk], di[msk] = moms[msk], dads[msk]
    mi[~msk] = moms[~msk]; di[~msk] = r.permutation(dads[~msk])
    par = np.repeat(np.arange(n_p), r.multinomial(N, np.full(n_p, 1 / n_p)))  # Vn = 2
    pm, pf = mi[par], di[par]
    w = (w[pm] + w[pf]) / 2 + sig * r.standard_normal(N)
    pi = (pi[pm] + pi[pf]) / 2
    G = ((r.random(G.shape) < G[pm] / 2).astype(np.int8)
         + (r.random(G.shape) < G[pf] / 2).astype(np.int8))
    return w, pi, G


def resid(Y, x):
    """Residualize columns of Y (n x k) or vector on covariate vector x (with intercept)."""
    xc = x - x.mean()
    Yc = Y - Y.mean(0)
    b = (xc @ Yc) / (xc @ xc)
    return Yc - np.multiply.outer(xc, b) if Yc.ndim == 2 else Yc - xc * b


def corr2(a, b):
    return np.corrcoef(a, b)[0, 1] ** 2


def gwas(w, G, cov=None):
    """beta_l = Cov(w_res, g_res)/Var(g_res)."""
    if cov is None:
        wr, Gr = w - w.mean(), G - G.mean(0)
    else:
        wr, Gr = resid(w, cov), resid(G, cov)
    return (wr @ Gr) / (Gr * Gr).sum(0)


def run(job):
    name, rho, F, N, Lp, La, n, times, seed = job
    r = np.random.default_rng(seed)
    L = Lp + La
    pb = r.uniform(0.3, 0.7, L); sg = r.choice([-1.0, 1.0], L)
    dl = sg * np.sqrt(4 * pb * (1 - pb) * F / (2 - F))
    pA, pB = pb - dl / 2, pb + dl / 2
    u = dl / (2 * pb * (1 - pb))
    ua = u[Lp:]
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    rA = np.random.default_rng(seed + 10_000); rB = np.random.default_rng(seed + 20_000)
    popA = init_pop(rA, N, pA, pB); popB = init_pop(rB, N, pA, pB)
    out = []
    for t in range(max(times) + 1):
        if t in times:
            wA, piA, GA = popA; wB, piB, GB = popB
            idx = rA.permutation(N); tr, te = idx[:n], idx[n:2 * n]
            teB = rB.permutation(N)[:n]
            Gtr = GA[tr, :Lp].astype(float); wtr = wA[tr]
            anc = lambda G: (G[:, Lp:] - 2 * pb[Lp:]) @ ua
            betas = {"none": gwas(wtr, Gtr), "anc": gwas(wtr, Gtr, anc(GA[tr]))}
            mu = Gtr.mean(0)
            for cov, b in betas.items():
                S_same = (GA[te, :Lp] - mu) @ b
                S_diff = (GB[teB, :Lp] - mu) @ b
                out.append((name, seed, t, cov, corr2(S_same, wA[te]), corr2(S_diff, wB[teB])))
        if t == max(times):
            break
        popA = step(rA, *popA, rho, sig)
        popB = step(rB, *popB, rho, sig)
    return out


if __name__ == "__main__":
    jobs = [(nm, rho, F, N, Lp, La, n, tt, 1000 * k + s)
            for k, (nm, rho, F, N, Lp, La, n, tt, reps) in enumerate(SCEN) for s in range(reps)]
    t0 = time.time()
    with open(RAW, "w") as fo, Pool(int(os.environ.get("N_CORES", 7))) as pool:
        fo.write("scen seed t gwas_cov R2_same R2_diff\n")
        for res in pool.imap_unordered(run, jobs):
            for (nm, seed, t, cov, r_same, r_diff) in res:
                fo.write(f"{nm} {seed} {t} {cov} {r_same:.6g} {r_diff:.6g}\n")
            fo.flush()
            print(f"job done {time.time()-t0:.0f}s", flush=True)
