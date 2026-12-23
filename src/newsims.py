"""Simulation engine (pairing, reproduction, transmission) shared by all simulations, and, when run as a script,
the mixing-drift equilibrium data equil.npy (App. C; Fig. floor, right)."""
import os
import numpy as np

def lam(rho):
    return (1 + rho) / 2


# ------------------------------------------------------------------ engine
def pair(w, rho, rng):
    N = len(w); n_p = N // 2
    perm = rng.permutation(N)
    A, B = perm[:n_p], perm[n_p:]
    A = A[np.argsort(w[A], kind="stable")]
    B = B[np.argsort(w[B], kind="stable")]
    k = int(round(rho * n_p))
    msk = np.zeros(n_p, bool)
    msk[rng.choice(n_p, k, replace=False)] = True
    mi = np.empty(n_p, int); di = np.empty(n_p, int)
    mi[msk], di[msk] = A[msk], B[msk]
    mi[~msk] = A[~msk]
    di[~msk] = rng.permutation(B[~msk])
    return mi, di

_NQ = {}
def pair_noisy(w, rho, rng):
    """Noisy-rank pairing: in each half, sort on the normal score of wealth rank plus Gaussian noise
    with variance 1/rho - 1, and pair by rank of this noisy score. Mates' scores are correlated ~rho,
    and no one is guaranteed a partner of equal rank (bivariate-normal-like assortment).
    rho = 0 gives random pairing."""
    N = len(w); n_p = N // 2
    if n_p not in _NQ:
        from statistics import NormalDist
        _NQ[n_p] = np.array([NormalDist().inv_cdf((i + 0.5) / n_p) for i in range(n_p)])
    perm = rng.permutation(N)
    tau = np.sqrt(1 / rho - 1) if rho > 0 else None
    def order(X):
        if tau is None:
            return rng.permutation(X)
        z = np.empty(n_p); z[np.argsort(w[X], kind="stable")] = _NQ[n_p]
        return X[np.argsort(z + tau * rng.standard_normal(n_p))]
    return order(perm[:n_p]), order(perm[n_p:])

def offspring_counts(N, wt, Vn, rng):
    """Offspring numbers of the N/2 pairs: total N, expected shares prop. to wt.
    Vn = 2: multinomial (variance 2(1 - 2/N) per pair at equal weights; the diploid
    Wright-Fisher value, Ne = N). Vn > 2: Dirichlet-multinomial with the Dirichlet
    concentration chosen so that the pair-count variance is Vn at equal weights."""
    K = len(wt)
    p = wt / wt.sum()
    if Vn == 2:
        return rng.multinomial(N, p)
    if Vn < 2:
        raise ValueError("Vn < 2 not supported")
    p0 = 1.0 / K
    r = Vn / (N * p0 * (1 - p0))          # (N + A)/(1 + A), A = K * alpha
    A = (N - r) / (r - 1)
    q = rng.dirichlet(A * p)
    return rng.multinomial(N, q)

def Ne_of(N, Vn):
    """Effective size of the model with pair offspring-number variance Vn."""
    return 4 * N / (2 + Vn)

def floor_r2(N, rho, Ne):
    """Mixing-drift equilibrium E[R^2]_inf = 1/N + lambda/(Ne (1 - lambda^2)) (Appendix C)."""
    L = lam(rho)
    return 1 / N + L / (Ne * (1 - L ** 2))

def step(w, G, pi, rho, sig_eps, rng, s=0.0, Vn=2, pairing="mixture"):
    """One generation. G: N x L int8 genotypes (or None). pi: N ancestry (or None).
    Pairs form by mixture assortment; offspring numbers from offspring_counts
    (fertility gradient s: pair weight max(0.05, 1 + s (m^w - mean)/sd)).
    pairing: "mixture" (default; fraction rho rank-matched, rest random) or "noisy" (pair_noisy)."""
    N = len(w)
    mi, di = pair(w, rho, rng) if pairing == "mixture" else pair_noisy(w, rho, rng)
    mw = (w[mi] + w[di]) / 2
    n_p = len(mi)
    if s == 0.0:
        wt = np.ones(n_p)
    else:
        wt = np.clip(1 + s * (mw - mw.mean()) / mw.std(), 0.05, None)
    counts = offspring_counts(N, wt, Vn, rng)
    par = np.repeat(np.arange(n_p), counts)
    pm, pf = mi[par], di[par]
    wch = (w[pm] + w[pf]) / 2 + sig_eps * rng.standard_normal(len(par))
    Gch = None
    if G is not None:
        Gch = ((rng.random((len(par), G.shape[1])) < G[pm] / 2).astype(np.int8)
               + (rng.random((len(par), G.shape[1])) < G[pf] / 2).astype(np.int8))
    pich = None if pi is None else (pi[pm] + pi[pf]) / 2
    return wch, Gch, pich

def mean_r2(w, G):
    """Mean squared population correlation between w and each segregating locus."""
    vg = G.var(0)
    seg = vg > 0
    wc = (w - w.mean())
    cov = wc @ (G[:, seg] - G[:, seg].mean(0)) / len(w)
    r2 = cov ** 2 / (w.var() * vg[seg])
    return r2.mean(), seg.mean()

def init_markers(N, L, fst0, frac_B, rng, pbar_rng=(0.3, 0.7)):
    """Group A (residents) vs group B (invaders/elite) differentiated at fst0 (Reynolds et al. 1983 two-population F_ST)."""
    pbar = rng.uniform(*pbar_rng, L)
    sgn = rng.choice([-1.0, 1.0], L)
    delta = sgn * np.sqrt(4 * pbar * (1 - pbar) * fst0 / (2 - fst0))
    pA, pB = pbar - delta / 2, pbar + delta / 2
    isB = np.zeros(N, bool)
    isB[: int(round(frac_B * N))] = True
    isB = rng.permutation(isB)
    P = np.where(isB[:, None], pB[None, :], pA[None, :])
    G = (rng.random((N, L)) < P).astype(np.int8) + (rng.random((N, L)) < P)
    return G.astype(np.int8), isB, np.sign(delta)

if __name__ == "__main__":
    OUT = os.environ.get("DATA_DIR", ".") + "/"
    # mixing-drift equilibrium (App. C, Fig. floor right)
    def run_equil(N, rho, L, burn, rec, seed):
        rng = np.random.default_rng(seed)
        # start with NO founder differentiation: pure drift equilibrium
        p0 = rng.uniform(0.3, 0.7, L)
        G = ((rng.random((N, L)) < p0).astype(np.int8) + (rng.random((N, L)) < p0)).astype(np.int8)
        w = (rng.random(N) < 0.5).astype(float)
        sig = np.sqrt(0.25 * (1 - rho) / 2)
        acc = []
        for t in range(burn + rec):
            w, G, _ = step(w, G, None, rho, sig, rng)
            if t >= burn:
                m, segfrac = mean_r2(w, G)
                acc.append(m)
        return np.mean(acc)

    eq = {}
    for rho in [0.0, 0.5, 0.8, 0.9, 0.95]:
        burn = int(30 + 8 / (1 - lam(rho) ** 2))
        eq[(2000, rho)] = np.mean([run_equil(2000, rho, 200, burn, 300, s)
                                   for s in (21, 22, 23, 24)])
        print("eq N=2000 rho", rho, eq[(2000, rho)])
    for rho in [0.0, 0.9]:
        burn = int(30 + 8 / (1 - lam(rho) ** 2))
        eq[(10000, rho)] = run_equil(10000, rho, 64, burn, 60, 31)
        print("eq N=10000 rho", rho, eq[(10000, rho)])
    np.save(OUT + "equil.npy", eq, allow_pickle=True)

    # ---- check against theory
    print("\nN*E[r2] vs N*floor_r2 = 1 + lam N/(Ne(1-lam^2)), Ne = N (Vn = 2):")
    for (N, rho), v in eq.items():
        print(f"N={N} rho={rho}: sim={N * v:.3f}  theory={N * floor_r2(N, rho, Ne_of(N, 2)):.3f}")
