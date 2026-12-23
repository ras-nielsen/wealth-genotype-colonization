"""App. H: Haseman-Elston and maximum-likelihood SNP heritability of wealth after an equal merger (N = 10^4,
V_n = 2, rank matching; rho = 0.95 with F = 0.01 and 0.05, rho = 0.8 with F = 0.05; 4 replicates).
Each run carries 2L unlinked markers at founder differentiation F; the first L form the GRM, the other L are
simulated alongside (the further markers of App. H) but not analysed here. At each checkpoint a random sample of
n = 4,000 is analysed:
  HE = sum_{i<j} y_i y_j A_ij / sum_{i<j} A_ij^2 (y standardized, A = Z Z'/L, Z standardized GRM markers)
  ML = maximum-likelihood estimate of h = s_g/(s_g+s_e) for V = s_g A + s_e I
and the population quantities c = Cov(w, pi), Vpi = Var(pi), r2 = Corr(w, pi)^2 and phi (theta_t of App. H).
Output: RESULTS_DIR/he_merger.txt."""
import os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize_scalar
from multiprocessing import Pool
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from newsims import step  # noqa: E402

HERE = os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__)))
FN = os.path.join(HERE, "he_merger.txt")
N = int(os.environ.get("HN", 10000)); NS = int(os.environ.get("HNS", 4000))
REPS = int(os.environ.get("HREPS", 4))
SCEN = [  # (rho, F, L, checkpoints)
    (0.95, 0.01, 1000, [1, 3, 10, 25, 50, 80]),
    (0.95, 0.05, 1000, [1, 3, 10, 25, 50, 80]),
    (0.80, 0.05, 1000, [1, 3, 10, 20, 40]),
]
COLS = "rho F L rep t c Vpi r2 phi HE ML"


def stdz(G):
    G = G.astype(float)
    sd = G.std(0); sd[sd == 0] = 1
    return (G - G.mean(0)) / sd


def he(y, Z):
    Lk = Z.shape[1]
    y = (y - y.mean()) / y.std()
    Zy = Z.T @ y
    Aii = (Z ** 2).sum(1) / Lk
    num = ((Zy @ Zy) / Lk - (y ** 2 * Aii).sum()) / 2
    ZtZ = Z.T @ Z
    den = ((ZtZ ** 2).sum() / Lk ** 2 - (Aii ** 2).sum()) / 2
    return num / den


def ml(y, Z):
    n, Lk = Z.shape
    y = (y - y.mean()) / y.std()
    U, sv, _ = np.linalg.svd(Z, full_matrices=False)
    s = sv ** 2 / Lk
    Uy = U.T @ y; resid = max(y @ y - Uy @ Uy, 1e-12); nz = n - len(s)
    def nll(h):
        d = h * s + (1 - h)
        q = (Uy ** 2 / d).sum() + resid / (1 - h)
        return 0.5 * (np.log(d).sum() + nz * np.log(1 - h) + n * np.log(q / n))
    return minimize_scalar(nll, bounds=(1e-6, 0.999), method="bounded").x


def run(job):
    rho, F, L, checks, rep = job
    rng = np.random.default_rng(7000 + 1000 * int(100 * rho) + int(1000 * F) + rep)
    L2 = 2 * L
    pbar = rng.uniform(0.3, 0.7, L2)
    sgn = rng.choice([-1.0, 1.0], L2)
    delta = sgn * np.sqrt(4 * pbar * (1 - pbar) * F / (2 - F))
    pA, pB = pbar - delta / 2, pbar + delta / 2
    isB = rng.permutation(np.arange(N) < N // 2)
    P = np.where(isB[:, None], pB[None, :], pA[None, :])
    G = ((rng.random((N, L2)) < P).astype(np.int8) + (rng.random((N, L2)) < P)).astype(np.int8)
    w = isB.astype(float); pi = w.copy()
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    out = []
    for t in range(max(checks) + 1):
        if t in checks:
            c = np.cov(w, pi)[0, 1]; Vpi = pi.var(); r2 = c ** 2 / (w.var() * Vpi)
            vg = G[:, :L].var(0)
            phi = np.mean(4 * delta[:L] ** 2 / vg) * Vpi
            idx = rng.choice(N, NS, replace=False)
            y = w[idx]; Z = stdz(G[idx, :L])
            HE = he(y, Z); MLh = ml(y, Z)
            row = f"{rho} {F} {L} {rep} {t} {c:.5g} {Vpi:.5g} {r2:.5g} {phi:.5g} {HE:.5g} {MLh:.5g}"
            with open(FN, "a") as f:
                f.write(row + "\n")
            print(row, flush=True)
            out.append(row)
        if t == max(checks):
            break
        w, G, pi = step(w, G, pi, rho, sig, rng)
    return out


if __name__ == "__main__":
    with open(FN, "w") as f:
        f.write(f"# he_merger.py N={N} sample n={NS} reps={REPS} Vn=2 {time.ctime()}\n# {COLS}\n")
    jobs = [(rho, F, L, ch, rep) for (rho, F, L, ch) in SCEN for rep in range(REPS)]
    with Pool(int(os.environ.get("N_CORES", 8))) as pool:
        for _ in pool.imap_unordered(run, jobs):
            pass
    print("done")
