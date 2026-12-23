"""App. H, Table tab:hepc: SNP-heritability estimates of wealth (no genetic effect) at the mixing-drift equilibrium.

Population: newsims model (rank-matching mixture pairing, V_n = 2, child wealth = midparent + N(0, 0.25 (1-rho)/2)),
no founder differentiation (p ~ U(0.2, 0.8), w ~ N(0, 0.25)), 50,000 unlinked markers. N = 10^4 with rho = 0.5, 0.8,
0.95 (run for 100, 150, 250 generations; samples n = N, N/5, N/20) and N = 5 x 10^4 with rho = 0.8, 0.95 (samples
n = N/5, N/20); 3 replicates. In each sample markers with minor-allele frequency < 0.01 are dropped; the GRM uses
the first L = 5,000 or all 50,000 markers (A = Z Z'/L, Z standardized in the sample).
Estimators (y = wealth standardized in the analysed set):
  HE_k     Haseman-Elston sum_{i<j} y_i y_j A_ij / sum_{i<j} A_ij^2 after regressing y on the top k eigenvectors
           of A (k = 0, 10) and re-standardizing.
  REML_k   restricted ML of h2 in V = s2 (h2 A + (1-h2) I) with intercept + top k eigenvectors of A as fixed
           effects, h2 bounded to [1e-6, 0.9999].
Sets: 'all' = whole sample; 'unrel' = after removing, greedily, one member of each pair with GRM entry > 0.025
(GRM from all markers).
Output: RESULTS_DIR/checks/h2_equilibrium.txt (+ _traj.txt). Summary: h2_summary.py.
Usage: python h2_equilibrium.py --list | --header | --task i
"""
import os, sys, time, argparse
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from newsims import pair, offspring_counts, lam
from gwas_equilibrium import transmit

OUT = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
os.makedirs(OUT, exist_ok=True)
FN = os.path.join(OUT, "h2_equilibrium.txt")
FT = os.path.join(OUT, "h2_equilibrium_traj.txt")
L_TOT = 50000
BLOCKS = (5000, 20000, 50000)   # the GRM is accumulated over these nested marker blocks
LGS = (5000, 50000)             # GRMs analysed
CUT = 0.025
VSTAR = 0.25
T_S0 = {0.5: 100, 0.8: 150, 0.95: 250}
KS = (0, 10)


def tasks():
    T = []
    for rep in range(3):
        for rho in (0.5, 0.8, 0.95):
            T.append(dict(N=10000, rho=rho, s=0.0, pairing="mixture", rep=rep, T=T_S0[rho], fracs=(1, 0.2, 0.05)))
    for rep in range(3):
        for rho in (0.8, 0.95):
            T.append(dict(N=50000, rho=rho, s=0.0, pairing="mixture", rep=rep, T=T_S0[rho], fracs=(0.2, 0.05)))
    return T


def seed_of(t):
    return [10, t["N"] // 1000, int(round(100 * t["rho"])), int(round(1000 * t["s"])), 0, t["rep"], 0, 0]


def tag(t):
    return f"N={t['N']} rho={t['rho']} s={t['s']} {t['pairing']} rep={t['rep']}"


# ------------------------------------------------------------------ simulation
def simulate(t, rng):
    N, rho, T = t["N"], t["rho"], t["T"]
    sig = np.sqrt(VSTAR * (1 - rho) / 2)
    p = rng.uniform(0.2, 0.8, L_TOT)
    G = np.empty((N, L_TOT), np.int8)
    for a in range(0, N, 2000):
        b = min(N, a + 2000)
        G[a:b] = (rng.random((b - a, L_TOT)) < p) + (rng.random((b - a, L_TOT)) < p).astype(np.int8)
    w = rng.standard_normal(N) * np.sqrt(VSTAR)
    traj = []; rr = []
    for g in range(T + 1):
        if g % 10 == 0 or g == T:
            f = G[:, :5000].mean(0) / 2
            Hz = (2 * f * (1 - f)).mean(); traj.append((g, Hz))
            with open(FT, "a") as fo:
                fo.write(f"{tag(t)} {g} {Hz:.5f}\n")
        if g == T:
            break
        mi, di = pair(w, rho, rng)
        counts = offspring_counts(N, np.ones(len(mi)), 2, rng)
        par = np.repeat(np.arange(len(mi)), counts)
        pm, pf = mi[par], di[par]
        rr.append(np.corrcoef(w[mi], w[di])[0, 1])
        w = (w[pm] + w[pf]) / 2 + sig * rng.standard_normal(N)
        G = transmit(G, pm, pf, rng)
    traj = np.array(traj); sel = traj[:, 0] >= T / 3
    tt = traj[sel, 0] - traj[sel, 0][0]; yy = np.log(traj[sel, 1] / traj[sel, 1][0])
    b = (tt * yy).sum() / (tt * tt).sum()
    ne = 1 / (2 * (1 - np.exp(b))) if b < 0 else np.inf
    return w, G, dict(Ne=ne, rho_real=np.mean(rr[-20:]))


# ------------------------------------------------------------------ estimators
def grms(Gs):
    """Nested GRMs A_LG (n x n, float64) from sample-standardized genotypes; returns {LG: (A, L_used)}."""
    n = Gs.shape[0]
    f = Gs.mean(0) / 2
    keep = np.minimum(f, 1 - f) >= 0.01
    idx = np.arange(L_TOT)
    S = np.zeros((n, n)); prev = np.zeros(L_TOT, bool); out = {}
    for lg in BLOCKS:
        new = (idx < lg) & keep & ~prev
        cols = np.flatnonzero(new)
        for a in range(0, len(cols), 5000):
            Z = Gs[:, cols[a:a + 5000]].astype(np.float32)
            Z -= Z.mean(0); Z /= Z.std(0)
            S += (Z @ Z.T).astype(np.float64)
        prev |= new
        Lu = int(prev.sum())
        if lg in LGS:
            out[lg] = (S / Lu, Lu)
    return out


def unrelated(A, cut=CUT):
    """Greedy: remove the individual with most pairs > cut until none remain. Returns kept indices, #pairs."""
    n = len(A)
    M = A > cut; np.fill_diagonal(M, False)
    npairs = int(M.sum() // 2)
    deg = M.sum(1).astype(np.int64); alive = np.ones(n, bool)
    while True:
        i = int(np.argmax(deg))
        if deg[i] == 0:
            break
        alive[i] = False; nb = np.flatnonzero(M[i] & alive)
        deg[nb] -= 1; deg[i] = 0; M[i, :] = False; M[:, i] = False
    return np.flatnonzero(alive), npairs


def reml(Uy2, ev, h_lo=1e-6, h_hi=0.9999):
    """REML: Uy2, ev = squared coordinates of y and eigenvalues of A over the coordinates that are NOT fixed
    effects, INCLUDING the constant eigenvector (eigenvalue ~0, y'1 = 0), which is removed by - log(1-h)."""
    m = len(ev) - 1
    def nll(h):
        d = h * ev + (1 - h)
        return 0.5 * (np.log(d).sum() - np.log(1 - h) + m * np.log((Uy2 / d).sum() / m))
    return minimize_scalar(nll, bounds=(h_lo, h_hi), method="bounded", options=dict(xatol=1e-5)).x


def estimators(A, ev, U, y):
    """ev descending, U matching. y centred, y'y = n."""
    n = len(y)
    dA = np.diag(A); sumA2 = (ev ** 2).sum(); ssd = (dA ** 2).sum()
    Uy = U.T @ y
    r = {}
    yAy = (ev * Uy ** 2).sum()
    r["num"] = (yAy - (y ** 2 * dA).sum()) / (n * (n - 1))
    r["den"] = (sumA2 - ssd) / (n * (n - 1))
    for k in KS:
        if k == 0:
            yr = y
        else:
            yr = y - U[:, :k] @ Uy[:k]
            yr = yr - yr.mean(); yr = yr * np.sqrt(n / (yr @ yr))
        Uyr = U.T @ yr
        num = (ev * Uyr ** 2).sum() - (yr ** 2 * dA).sum()
        r[f"HE{k}"] = num / (sumA2 - ssd)
        h = reml(Uy[k:] ** 2, ev[k:]); r[f"REML{k}"] = h; r[f"bnd{k}"] = int(h > 0.999)
    return r


COLS = ["HE0", "HE10", "REML0", "REML10", "bnd0", "bnd10", "num", "den"]


def he_theory(rho, Ne, L):
    """Eq. hepedigree."""
    lm = lam(rho)
    return lm / (1 - lm ** 2) / (Ne / L + 2 / 3)


HEADER = f"""# h2_equilibrium  L_TOT={L_TOT}  LGS={LGS}  cutoff={CUT}  {time.ctime()}
# One line per (setting, replicate, sample size n, analysed set, GRM marker set). Columns:
#  N rho s pairing rep : population size; mates' wealth-correlation parameter; fertility gradient; pairing; replicate
#  gen        generation sampled;  n  sample size (random, without replacement, from the N of that generation)
#  set        all = whole sample; unrel = after the 0.025 relatedness cutoff (GRM from all markers, greedy)
#  n_used     number of individuals analysed;  npairs  number of pairs with GRM entry > 0.025 in the sample
#  LG         nominal number of GRM markers;  L  markers actually used (sample MAF >= 0.01)
#  HE0 HE10   Haseman-Elston h2, y residualized on 0/10 top GRM eigenvectors (PCs)
#  REML0 REML10  REML h2 with intercept + 0/10 PCs as fixed effects (bounded [1e-6, 0.9999])
#  bnd0 bnd10 1 if the REML estimate is at the upper bound (> 0.999)
#  num        mean over pairs i != j of y_i y_j A_ij;  den  mean over pairs i != j of A_ij^2
#  th_HE      Eq. hepedigree with N_e = N and L:  [lam/(1-lam^2)] / (N/L + 2/3)
#  th_num     lam/(N (1-lam^2));  th_den  1/L + 2/(3N)
#  Ne_het     N_e from decline of mean heterozygosity (first 5,000 markers) over generations gen/3..gen
#  rho_real   realized mates' wealth correlation (mean of last 20 generations)
N rho s pairing rep gen n set n_used npairs LG L {' '.join(COLS)} th_HE th_num th_den Ne_het rho_real"""


def run_task(t):
    t0 = time.time()
    rng = np.random.default_rng(seed_of(t))
    w, G, ex = simulate(t, rng)
    N, rho = t["N"], t["rho"]; lm = lam(rho)
    print(f"{tag(t)} simulated {time.time() - t0:.0f}s Ne={ex['Ne']:.0f}", flush=True)
    for fr in t["fracs"]:
        n = int(round(fr * N))
        idx = np.sort(rng.choice(N, n, replace=False))
        y0 = w[idx]
        Gd = grms(G[idx])
        keep, npairs = unrelated(Gd[LGS[-1]][0])
        lines = []
        for lg in LGS:
            A, Lu = Gd[lg]
            for st, ii in (("all", np.arange(n)), ("unrel", keep)):
                As = A if st == "all" else A[np.ix_(ii, ii)]
                ev, U = eigh(As, driver="evd")
                ev = ev[::-1].copy(); U = U[:, ::-1].copy()
                yy = y0[ii]
                yy = (yy - yy.mean()) / yy.std()
                r = estimators(As, ev, U, yy)
                vals = " ".join(f"{r[c]:.5g}" if not c.startswith("bnd") else str(r[c]) for c in COLS)
                lines.append(f"{N} {rho} {t['s']} {t['pairing']} {t['rep']} {t['T']} {n} {st} "
                             f"{len(ii)} {npairs} {lg} {Lu} {vals} {he_theory(rho, N, Lu):.5g} "
                             f"{lm / (N * (1 - lm ** 2)):.5g} {1 / Lu + 2 / (3 * N):.5g} {ex['Ne']:.0f} {ex['rho_real']:.4f}")
                del U
        with open(FN, "a") as fo:
            fo.write("\n".join(lines) + "\n")
        print(f"{tag(t)} n={n} kept_unrel={len(keep)} done total {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--header", action="store_true")
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    T = tasks()
    if a.list:
        for i, t in enumerate(T):
            print(i, tag(t), t["T"])
    elif a.header:
        with open(FN, "w") as fo:
            fo.write(HEADER + "\n")
        with open(FT, "w") as fo:
            fo.write("# setting  generation  mean 2p(1-p) over the first 5,000 markers\n")
    else:
        run_task(T[a.task])
