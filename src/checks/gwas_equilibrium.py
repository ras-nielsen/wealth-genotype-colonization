"""App. H, Table tab:gwaseq: single-marker association tests of wealth at the mixing-drift equilibrium, with and
without correction for population structure, and after repeated colonization.

Populations (newsims model: rank-matching mixture pairing, V_n = 2, child wealth = midparent + N(0, 0.25 (1-rho)/2),
N = 10^4) carry L_TEST = 20,000 tested and L_HO further unlinked markers (L_HO = 10,000; GE_MODE=lg: 50,000).
Models:
  eq  : no founder differentiation (p ~ U(0.2, 0.8), w ~ N(0, 0.25)); rho = 0.5, 0.8, 0.95 (lg: 0.8, 0.95), sampled at
        generation 100, 150, 250; random samples of n = N and n = N/10.
  inv : repeated colonization as newsims2_inv.run_invasions (rho = 0.9, F_ST = 0.02, f = 0.1, five waves 30
        generations apart, colonists at mean + 3 SD), sampled at generation 135 (n = N).
3 replicates per setting. Markers with sample minor-allele frequency < 0.01 are dropped.
Per sample, wealth y and a random permutation of it (control) are tested marker by marker:
  raw      : OLS of y on the marker.
  PC10_all : OLS with the 10 top eigenvectors of the GRM from all markers (tested + further).
  LMM_all, LMM_ho : GLS with V = h2 A + (1-h2) I, A from all markers / from the further markers only; h2 by ML.
Statistic t^2 = df r^2/(1-r^2); p from t_df; chi2 = upper chi^2_1 quantile of p.
Output: RESULTS_DIR/checks/gwas_equilibrium[_lg].txt (+ _traj.txt). Summary: gwas_summary.py.
Usage: python gwas_equilibrium.py --list | --header | --task i
"""
import os, sys, time, argparse
import numpy as np
from scipy import stats
from scipy.linalg import eigh
from scipy.optimize import minimize_scalar
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from newsims import pair, offspring_counts, floor_r2, lam

MODE = os.environ.get("GE_MODE", "full")
OUT = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
os.makedirs(OUT, exist_ok=True)
SUF = "_lg" if MODE == "lg" else ""
FN = os.path.join(OUT, f"gwas_equilibrium{SUF}.txt")
FT = os.path.join(OUT, f"gwas_equilibrium{SUF}_traj.txt")
L_TEST = 20000
L_HO = 50000 if MODE == "lg" else 10000
REPS = 3
VSTAR = 0.25
T_S0 = {0.5: 100, 0.8: 150, 0.95: 250}
METHODS = ["raw", "PC10_all", "LMM_all", "LMM_ho"]
THR = (1e-3, 1e-5, 5e-8)
CHI_MED = stats.chi2.ppf(0.5, 1)  # 0.4549


def tasks():
    T = []
    for rep in range(REPS):
        for rho in ((0.8, 0.95) if MODE == "lg" else (0.5, 0.8, 0.95)):
            T.append(dict(model="eq", N=10000, rho=rho, s=0.0, pairing="mixture", rep=rep, T=T_S0[rho], fracs=(1, 0.1)))
        if MODE != "lg":
            T.append(dict(model="inv", N=10000, rho=0.9, s=0.0, pairing="mixture", rep=rep, T=135, fracs=(1,)))
    return T


def seed_of(t):
    return [{"eq": 1, "inv": 2}[t["model"]], t["N"] // 1000, int(round(100 * t["rho"])), int(round(1000 * t["s"])),
            0, t["rep"], 0, {"full": 0, "lg": 77}[MODE]]


# ------------------------------------------------------------------ simulation
def transmit(G, pm, pf, rng, chunk=2000):
    n, L = len(pm), G.shape[1]
    nb = (L + 7) // 8
    out = np.empty((n, L), np.int8)
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        g = np.zeros((b - a, L), np.int8)
        for par in (pm, pf):
            gp = G[par[a:b]]
            bits = np.unpackbits(rng.integers(0, 256, (b - a, nb), dtype=np.uint8), axis=1, count=L).view(np.int8)
            g += (gp + bits) >> 1                      # allele passed on: g=0 -> 0, g=2 -> 1, g=1 -> random bit
        out[a:b] = g
    return out


def step_g(w, G, pi, rho, sig, rng):
    """newsims.step (s = 0, V_n = 2) with block-wise transmission."""
    N = len(w)
    mi, di = pair(w, rho, rng)
    n_p = len(mi)
    counts = offspring_counts(N, np.ones(n_p), 2, rng)
    par = np.repeat(np.arange(n_p), counts)
    pm, pf = mi[par], di[par]
    pich = None if pi is None else (pi[pm] + pi[pf]) / 2
    wch = (w[pm] + w[pf]) / 2 + sig * rng.standard_normal(len(par))
    rho_real = np.corrcoef(w[mi], w[di])[0, 1]
    return wch, transmit(G, pm, pf, rng), pich, rho_real


def pop_stats(w, G, blk=2000):
    """N * mean over segregating markers of Corr(w, g)^2, and mean 2p(1-p); column blocks to save memory."""
    N, L = G.shape
    wc = (w - w.mean()).astype(np.float32)
    m1 = np.empty(L); m2 = np.empty(L); cw = np.empty(L)
    for a in range(0, L, blk):
        Gb = G[:, a:a + blk].astype(np.float32)
        m1[a:a + blk] = Gb.mean(0, dtype=np.float64); m2[a:a + blk] = (Gb * Gb).mean(0, dtype=np.float64)
        cw[a:a + blk] = wc @ Gb / N
    vg = m2 - m1 ** 2; seg = vg > 1e-12; p = m1 / 2
    return N * (cw[seg] ** 2 / (w.var() * vg[seg])).mean(), (2 * p * (1 - p)).mean()


def simulate(t, rng, Ltot):
    N, rho, T = t["N"], t["rho"], t["T"]
    sig = np.sqrt(VSTAR * (1 - rho) / 2)
    pi = None; extra = {}
    if t["model"] == "eq":
        p = rng.uniform(0.2, 0.8, Ltot)
        G = np.empty((N, Ltot), np.int8)
        for a in range(0, N, 2000):
            b = min(N, a + 2000)
            G[a:b] = (rng.random((b - a, Ltot)) < p) + (rng.random((b - a, Ltot)) < p).astype(np.int8)
        w = rng.standard_normal(N) * np.sqrt(VSTAR)
    else:  # inv: as newsims2_inv.run_invasions
        Tint, nwave, F, f = 30, 5, 0.02, 0.1
        Vs = f * (1 - f); sig = np.sqrt(Vs * (1 - rho) / 2)
        w = rng.standard_normal(N) * np.sqrt(Vs)
        p0 = rng.uniform(0.3, 0.7, Ltot)
        d = np.sqrt(4 * p0 * (1 - p0) * F / (2 - F))
        G = ((rng.random((N, Ltot)) < p0).astype(np.int8) + (rng.random((N, Ltot)) < p0)).astype(np.int8)
        pi = np.zeros((N, nwave))
    traj = []; rr = []
    for g in range(T + 1):
        if t["model"] == "inv" and g % 30 == 0 and g // 30 < 5:
            k = g // 30
            idx = rng.choice(N, int(0.1 * N), replace=False)
            wnew = w.mean() + 3 * w.std()
            pk = p0 + rng.choice([-1.0, 1.0], Ltot) * d
            w[idx] = wnew
            G[idx] = ((rng.random((len(idx), Ltot)) < pk).astype(np.int8)
                      + (rng.random((len(idx), Ltot)) < pk)).astype(np.int8)
            pi[idx] = 0.0; pi[idx, k] = 1.0
        if g % 10 == 0 or g == T:
            nr2, H = pop_stats(w, G)
            traj.append((g, nr2, H))
            with open(FT, "a") as fo:
                fo.write(f"{tag(t)} {g} {nr2:.3f} {H:.5f}\n")
        if g == T:
            break
        w, G, pi, r = step_g(w, G, pi, rho, sig, rng)
        rr.append(r)
    traj = np.array(traj)
    # N_e from decline of mean heterozygosity over the last two thirds of the run (as selection_markers.py)
    sel = traj[:, 0] >= T / 3
    tt = traj[sel, 0] - traj[sel, 0][0]; y = np.log(traj[sel, 2] / traj[sel, 2][0])
    b = (tt * y).sum() / (tt * tt).sum()
    ne = 1 / (2 * (1 - np.exp(b))) if b < 0 else np.inf
    win = traj[:, 0] >= 0.6 * T
    extra.update(Ne=ne, NR2_end=traj[-1, 1], NR2_win=traj[win, 1].mean(), rho_real=np.mean(rr[-20:]))
    return w, G, extra


# ------------------------------------------------------------------ analysis
def grm_eig(Z):
    A = Z @ Z.T / Z.shape[1]
    ev, U = eigh(A, driver="evd", overwrite_a=False)
    o = np.argsort(ev)[::-1]
    return A, np.clip(ev[o], 0, None), U[:, o]


def he(A, y):
    dA = np.diag(A)
    return ((y @ A @ y - (y ** 2 * dA).sum()) / 2) / (((A ** 2).sum() - (dA ** 2).sum()) / 2)


def ml_h(Uy, ev):
    n = len(Uy)
    def nll(h):
        d = h * ev + (1 - h)
        return 0.5 * (np.log(d).sum() + n * np.log((Uy ** 2 / d).sum() / n))
    return minimize_scalar(nll, bounds=(1e-6, 0.999), method="bounded").x


def summarize(t2, df):
    p = 2 * stats.t.sf(np.sqrt(t2), df)
    chi = stats.chi2.isf(p, 1)
    bad = ~np.isfinite(chi) | (p <= 0)
    chi[bad] = t2[bad]
    lgc = np.median(chi) / CHI_MED
    pgc = stats.chi2.sf(chi / lgc, 1)                     # genomic-control-corrected p-values
    return dict(mean=chi.mean(), lgc=lgc, c=[int((p < a).sum()) for a in THR], mx=chi.max(),
                cgc=[int((pgc < a).sum()) for a in THR])


def analyse(y, Gs, prng):
    n = len(y)
    f = Gs.mean(0) / 2
    keep = (np.minimum(f, 1 - f) >= 0.01)
    ktest = keep.copy(); ktest[L_TEST:] = False
    kho = keep.copy(); kho[:L_TEST] = False
    Z = Gs[:, keep].astype(float)
    Z -= Z.mean(0); Z /= Z.std(0)
    Lt = int(ktest.sum())
    X = Z[:, :Lt]; Zho = Z[:, Lt:]
    A_all, ev_all, U_all = grm_eig(Z)
    UX_all = U_all.T @ X
    A_ho, ev_ho, U_ho = grm_eig(Zho)
    UX_ho = U_ho.T @ X
    xx = (X ** 2).sum(0)                               # = n
    res = {}
    for ytype, yy in (("real", y), ("perm", prng.permutation(y))):
        yy = (yy - yy.mean()) / yy.std()
        xy = X.T @ yy
        out = {}
        r2 = xy ** 2 / (xx * n); out["raw"] = summarize((n - 2) * r2 / (1 - r2), n - 2)
        k = 10
        Px, Py = UX_all[:k], (U_all.T @ yy)[:k]
        a = xy - Px.T @ Py; bx = xx - (Px ** 2).sum(0); by = n - Py @ Py
        r2 = a ** 2 / (bx * by)
        out["PC10_all"] = summarize((n - 2 - k) * r2 / (1 - r2), n - 2 - k)
        h = {}
        for nm, U, UX, ev, k in (("LMM_all", U_all, UX_all, ev_all, 0), ("LMM_ho", U_ho, UX_ho, ev_ho, 0)):
            Uy = (U.T @ yy)[k:]; UXk = UX[k:]; evk = ev[k:]
            hh = ml_h(Uy, evk); h[nm] = hh
            d = hh * evk + (1 - hh)
            a = (UXk * (Uy / d)[:, None]).sum(0)
            bx = (UXk ** 2 / d[:, None]).sum(0); by = (Uy ** 2 / d).sum()
            r2 = a ** 2 / (bx * by)
            out[nm] = summarize((n - 2 - k) * r2 / (1 - r2), n - 2 - k)
        res[ytype] = dict(stats=out, he_ho=he(A_ho, yy), he_all=he(A_all, yy),
                          ml_ho=h["LMM_ho"], ml_all=h["LMM_all"], Lt=Lt)
    return res


def tag(t):
    return f"{t['model']} N={t['N']} rho={t['rho']} s={t['s']} {t['pairing']} rep={t['rep']}"


HEADER = f"""# gwas_equilibrium  mode={MODE}  L_TEST={L_TEST} L_HO={L_HO}  {time.ctime()}
# One line per (setting, replicate, sample size n, phenotype, correction method). Columns:
#  model      eq = mixing-drift equilibrium (no founder differentiation); inv = repeated colonization
#  N rho s pairing rep : population size, mates' wealth correlation parameter, fertility gradient, pairing model,
#             replicate
#  gen        generation at which the population was sampled
#  n          sample size (random sample without replacement from the N individuals of that generation)
#  y          real = simulated wealth; perm = wealth randomly permuted among the n (null control)
#  method     raw / PC10_all / LMM_all / LMM_ho (see script docstring)
#  Lt         number of tested markers (sample minor-allele frequency >= 0.01)
#  meanchi2   mean over tested markers of chi^2 (1 df) statistic
#  lamGC      median chi^2 / 0.4549 (genomic-control lambda)
#  obs3 obs5 obs8   number of tested markers with p < 1e-3, 1e-5, 5e-8
#  exp3 exp5 exp8   expected numbers under the null, Lt * threshold
#  maxchi2    largest chi^2 among tested markers
#  hHE_ho hHE_all   Haseman-Elston h2 with the GRM from further / all markers (same phenotype y)
#  hML_ho hML_all   maximum-likelihood h2 with the GRM from further / all markers
#  NR2_end    N * mean over all segregating markers of Corr(w, g)^2 in the whole population at 'gen'
#  NR2_win    same, averaged over recorded generations >= 0.6 * gen (every 10 generations)
#  NR2_th     N * E[R^2] from Eq. floor, 1 + lam N/(N (1-lam^2)) with N_e = N, lam = (1+rho)/2
#  Ne_het     N_e from decline of mean marker heterozygosity over generations gen/3 .. gen
#  rho_real   realized correlation of mates' wealth, mean over the last 20 generations
#  th_N       theory E[chi^2]-1 = n lam/(N (1-lam^2)) (Eq. chifloor with N_e = N)
#  th_Ne      same with N_e = Ne_het
#  th_model   inv: n (E[R^2]_t - 1/N) from newsims2_inv.predict; eq: = th_N
model N rho s pairing rep gen n y method Lt meanchi2 lamGC obs3 obs5 obs8 exp3 exp5 exp8 maxchi2 hHE_ho hHE_all hML_ho hML_all NR2_end NR2_win NR2_th Ne_het rho_real th_N th_Ne th_model"""


HEADER_LG = """ LG gc3 gc5 gc8
# lg mode: LG = number of further markers; gc3 gc5 gc8 = numbers of tested markers with genomic-control-corrected
#   p < 1e-3, 1e-5, 5e-8 (chi^2 divided by lamGC)."""


def run_task(t):
    t0 = time.time()
    rng = np.random.default_rng(seed_of(t))
    w, G, ex = simulate(t, rng, L_TEST + L_HO)
    N = t["N"]
    tsim = time.time() - t0
    for fr in t["fracs"]:
        n = int(round(fr * N))
        idx = np.sort(rng.choice(N, n, replace=False))
        res = analyse(w[idx], G[idx], np.random.default_rng(seed_of(t) + [n]))
        write_res(t, ex, n, res, L_HO if MODE == "lg" else None)
        print(f"{tag(t)} n={n} done  sim {tsim:.0f}s total {time.time() - t0:.0f}s", flush=True)


def write_res(t, ex, n, res, LG):
    N, rho = t["N"], t["rho"]; lm = lam(rho)
    thN = n * lm / (N * (1 - lm ** 2)); thNe = n * lm / (ex["Ne"] * (1 - lm ** 2))
    if t["model"] == "inv":
        from newsims2_inv import predict
        pred = predict(N, rho, 0.02, 0.1, 30, 5, t["T"])[0][t["T"]]
        thm = n * (pred - 1 / N)
    else:
        thm = thN
    lines = []
    for yt in ("real", "perm"):
        r = res[yt]
        for m in METHODS:
            st = r["stats"][m]
            lines.append(f"{t['model']} {N} {rho} {t['s']} {t['pairing']} {t['rep']} {t['T']} {n} {yt} {m} "
                         f"{r['Lt']} {st['mean']:.4f} {st['lgc']:.4f} {st['c'][0]} {st['c'][1]} {st['c'][2]} "
                         f"{r['Lt']*THR[0]:.3g} {r['Lt']*THR[1]:.3g} {r['Lt']*THR[2]:.3g} {st['mx']:.2f} "
                         f"{r['he_ho']:.4f} {r['he_all']:.4f} {r['ml_ho']:.4f} {r['ml_all']:.4f} "
                         f"{ex['NR2_end']:.3f} {ex['NR2_win']:.3f} {N * floor_r2(N, rho, N):.3f} {ex['Ne']:.0f} "
                         f"{ex['rho_real']:.4f} {thN:.4f} {thNe:.4f} {thm:.4f}"
                         + ("" if LG is None else f" {LG} {st['cgc'][0]} {st['cgc'][1]} {st['cgc'][2]}"))
    with open(FN, "a") as fo:
        fo.write("\n".join(lines) + "\n")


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
            fo.write(HEADER + ("" if MODE != "lg" else HEADER_LG) + "\n")
        with open(FT, "w") as fo:
            fo.write("# setting  generation  N*mean_R^2(all segregating markers)  mean 2p(1-p)\n")
    else:
        run_task(T[a.task])
