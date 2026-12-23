"""App. H, Tables tab:elitestruct and tab:elitegwas: elite over-reproduction (fertility gradient s) at the
mixing-drift equilibrium, N = 10^4, run for 4,000 generations, 4 replicates per setting.

Model: newsims.step rules (pairing newsims.pair, rank-matching mixture, or newsims.pair_noisy, stochastic rank
matching; pair weight max(0.05, 1 + s z), z = standardized midparent wealth; multinomial offspring numbers; child
wealth = midparent + N(0, 0.25 (1-rho)/2)). Start: unrelated founders, w ~ N(0, 0.25).
Tracked every 10 generations (elite_equilibrium_traj.txt):
  - the pedigree kinship matrix Psi (exact expected kinship given the realized pedigree, re-referenced to the current
    population each generation; the mean entry before re-referencing is the per-generation loss of heterozygosity a,
    N_e = 1/(2a)); NR2_ped = y'Ky/N with K the expected GRM from Psi and y standardized wealth (the quantity of
    Eq. floor for infinitely many unlinked markers);
  - for a random sample of 2,000: eigen-decomposition of the pedigree GRM and the share of the excess y'Ky/n - 1
    carried by the leading eigenvector, and its correlation with wealth;
  - a 2,000-marker panel re-seeded every 400 generations.
Every 50 generations (elite_equilibrium_clan.txt): expected genetic contributions of the ancestors D = 25, 50, 100,
200 generations back.
End points TE = 2,000 and 4,000: a panel of further markers is seeded 'delta' generations before TE; at TE random
samples of n = N, N/5, N/10 are analysed: single-marker tests (raw, 10 PCs, LMM, genomic control; as
gwas_equilibrium.py) with 20,000 tested and 50,000 further markers (elite_equilibrium_gwas.txt), and
Haseman-Elston / REML SNP heritability with the GRM of the 50,000 further markers (as h2_equilibrium.py;
elite_equilibrium_h2.txt).
Summaries: elitestruct_summary.py, elite_summary.py.
Usage: python elite_equilibrium.py --list | --header | --task i
"""
import os, sys, time, argparse, fcntl
from collections import deque
import numpy as np
from scipy.linalg import eigh
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from newsims import pair, pair_noisy, offspring_counts
from gwas_equilibrium import transmit, summarize, ml_h, pop_stats, THR
from h2_equilibrium import estimators, COLS as H2COLS

OUT = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
os.makedirs(OUT, exist_ok=True)
F_TRAJ, F_CLAN, F_GWAS, F_H2 = (os.path.join(OUT, f"elite_equilibrium_{k}.txt") for k in ("traj", "clan", "gwas", "h2"))
LOCKDIR = os.environ.get("EE_LOCKDIR", os.path.join(OUT, "ee_locks"))
NSLOTS = int(os.environ.get("EE_SLOTS", 8))          # max concurrent end-point analyses (memory)
VSTAR = 0.25
L_TEST, L_HO = 20000, 50000
BLOCKS = (5000, 20000, 50000)   # the further-marker GRM is accumulated over these nested blocks
DEPTHS = (25, 50, 100, 200)
NSAMP_TRAJ = 2000


def tasks():
    T = []
    for rep in range(4):
        for rho, s, pairing in ((0.95, 0.02, "mixture"), (0.95, 0.05, "mixture"), (0.95, 0.1, "mixture"),
                                (0.8, 0.1, "mixture"), (0.95, 0.0, "mixture"), (0.95, 0.05, "noisy")):
            strong = pairing == "mixture" and s >= 0.05
            T.append(dict(N=10000, rho=rho, s=s, pairing=pairing, rep=rep, TE=(2000, 4000),
                          delta=300 if strong else 600, Lseed=200000 if strong else 100000,
                          Ltraj=2000, reseed=400, kin=True, fracs=(1, 0.2, 0.1)))
    return T


def seed_of(t):
    return [20, t["N"] // 1000, int(round(100 * t["rho"])), int(round(1000 * t["s"])),
            {"mixture": 0, "noisy": 1}[t["pairing"]], t["rep"], 0]


def tag(t):
    return f"N={t['N']} rho={t['rho']} s={t['s']} {t['pairing']} rep={t['rep']}"


def wr(fn, line):
    with open(fn, "a") as fo:
        fo.write(line + "\n")


# ------------------------------------------------------------------ model
def step(w, rho, sig, rng, s, pairing):
    """One generation of newsims.step (wealth and parents only). Returns child wealth, mother/father indices
    (into the parents' generation) and diagnostics of the fertility weights."""
    N = len(w)
    mi, di = pair(w, rho, rng) if pairing == "mixture" else pair_noisy(w, rho, rng)
    mw = (w[mi] + w[di]) / 2
    n_p = len(mi)
    z = (mw - mw.mean()) / mw.std()
    if s == 0.0:
        wt = np.ones(n_p)
    else:
        wt = np.clip(1 + s * z, 0.05, None)
    counts = offspring_counts(N, wt, 2, rng)
    par = np.repeat(np.arange(n_p), counts)
    pm, pf = mi[par], di[par]
    wch = (w[pm] + w[pf]) / 2 + sig * rng.standard_normal(len(par))
    diag = dict(minz=z.min(), fclip=float((1 + s * z < 0.05).mean()) if s > 0 else 0.0,
                rho_real=np.corrcoef(w[mi], w[di])[0, 1], maxcount=int(counts.max()))
    return wch, pm, pf, diag


def kin_update(P, pm, pf):
    """Pedigree kinship one generation forward, then re-referenced to the new population. Returns (P', a)."""
    X = P[pm]; X += P[pf]
    XT = np.ascontiguousarray(X.T); del X
    Pn = XT[pm]; Pn += XT[pf]; del XT
    Pn *= np.float32(0.25)
    Pn[np.arange(len(pm)), np.arange(len(pm))] = 0.5 * (1.0 + P[pm, pf])
    a = float(Pn.mean(dtype=np.float64))
    Pn -= np.float32(a); Pn /= np.float32(1 - a)
    return Pn, a


def ped_grm(P, idx=None):
    """Expected GRM (centred in the set, unit mean diagonal) of individuals idx from kinship P."""
    K = (P if idx is None else P[np.ix_(idx, idx)]).astype(np.float64)
    K -= K.mean(0)[None, :]; K -= K.mean(1)[:, None]
    return K / np.diag(K).mean()


def stdz(y):
    y = y - y.mean()
    return y / y.std()


def nr2_ped(P, w):
    y = stdz(w).astype(np.float32)
    d = float(np.diag(P).mean(dtype=np.float64)) - float(P.mean(dtype=np.float64))
    return float(y.astype(np.float64) @ (P @ y).astype(np.float64)) / (len(w) * d)


def spec_stats(K, y, k=10):
    """K: centred, unit-diagonal expected GRM of a sample; y standardized. Eigen summary of the excess y'(K-I)y."""
    n = len(y)
    ev, U = eigh(K, driver="evd")
    ev = ev[::-1]; U = U[:, ::-1]
    cy = U.T @ y                                       # sum cy^2 = n
    contrib = (ev - 1) * cy ** 2
    tot = contrib.sum()
    off = K[~np.eye(n, dtype=bool)]
    return dict(excess=tot / n, num=(y @ K @ y - (y ** 2 * np.diag(K)).sum()) / (n * (n - 1)),
                msq=float((off ** 2).mean()), f025=float((off > 0.025).mean()), f0625=float((off > 0.0625).mean()),
                ev=ev[:k].copy(), cor=np.abs(cy[:k]) / np.sqrt(n), share1=contrib[0] / tot,
                share10=contrib[:k].sum() / tot, U=U[:, :k].copy())


def init_panel(N, L, rng):
    p = rng.uniform(0.2, 0.8, L)
    G = np.empty((N, L), np.int8)
    for a in range(0, N, 2000):
        b = min(N, a + 2000)
        G[a:b] = (rng.random((b - a, L)) < p) + (rng.random((b - a, L)) < p).astype(np.int8)
    return G


def contributions(hist, D, N_anc):
    """Expected genetic contribution of each individual D generations back to the current population."""
    c = np.full(len(hist[-1][0]), 1.0 / len(hist[-1][0]))
    for k in range(1, D + 1):
        pm, pf = hist[-k]
        nprev = N_anc
        c = np.bincount(pm, c / 2, nprev) + np.bincount(pf, c / 2, nprev)
    return c


def descend(hist, D, anc_idx, N):
    """Fraction of each current individual's genome expected from each ancestor in anc_idx (D generations back)."""
    F = np.zeros((N, len(anc_idx)))
    F[anc_idx, np.arange(len(anc_idx))] = 1.0
    for k in range(D, 0, -1):
        pm, pf = hist[-k]
        F = (F[pm] + F[pf]) / 2
    return F


# ------------------------------------------------------------------ end-point analyses
class Slot:
    """File-lock semaphore limiting concurrent memory-heavy analyses."""
    def __enter__(self):
        os.makedirs(LOCKDIR, exist_ok=True)
        while True:
            for i in range(NSLOTS):
                fh = open(os.path.join(LOCKDIR, f"slot{i}"), "w")
                try:
                    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self.fh = fh
                    return self
                except OSError:
                    fh.close()
            time.sleep(20)

    def __exit__(self, *a):
        fcntl.flock(self.fh, fcntl.LOCK_UN); self.fh.close()


def zblock(Gs, cols):
    Z = Gs[:, cols].astype(np.float32)
    Z -= Z.mean(0); Z /= Z.std(0)
    return Z


def grm_sum(Gs, cols, blk=5000):
    n = Gs.shape[0]
    S = np.zeros((n, n))
    for a in range(0, len(cols), blk):
        Z = zblock(Gs, cols[a:a + blk])
        S += (Z @ Z.T).astype(np.float64)
    return S


def eig_desc(A):
    ev, U = eigh(A, driver="evd")
    return np.clip(ev[::-1], 0, None).copy(), U[:, ::-1].copy()


def gwas_methods(yy, X, U_all, ev_all, UX_all, U_ho, ev_ho, UX_ho):
    n = len(yy)
    xx = (X.astype(np.float64) ** 2).sum(0)
    xy = X.T.astype(np.float64) @ yy
    out = {}
    r2 = xy ** 2 / (xx * n); out["raw"] = summarize((n - 2) * r2 / (1 - r2), n - 2)
    k = 10
    Px, Py = UX_all[:k], (U_all.T @ yy)[:k]
    a = xy - Px.T @ Py; bx = xx - (Px ** 2).sum(0); by = n - Py @ Py
    r2 = a ** 2 / (bx * by)
    out["PC10_all"] = summarize((n - 2 - k) * r2 / (1 - r2), n - 2 - k)
    hs = {}
    for nm, U, UX, ev in (("LMM_all", U_all, UX_all, ev_all), ("LMM_ho", U_ho, UX_ho, ev_ho)):
        Uy = U.T @ yy
        hh = ml_h(Uy, ev); hs[nm] = hh
        d = hh * ev + (1 - hh)
        a = (UX * (Uy / d)[:, None]).sum(0)
        bx = (UX ** 2 / d[:, None]).sum(0); by = (Uy ** 2 / d).sum()
        r2 = a ** 2 / (bx * by)
        out[nm] = summarize((n - 2) * r2 / (1 - r2), n - 2)
    return out, hs


GW_METHODS = ["raw", "PC10_all", "LMM_all", "LMM_ho"]


def endpoint(t, TE, w, G, P, PD, ex, rng):
    N = len(w)
    pre = f"{N} {t['rho']} {t['s']} {t['pairing']} {t['rep']} {TE}"
    for fr in t["fracs"]:
        n = int(round(fr * N))
        idx = np.sort(rng.choice(N, n, replace=False))
        t0 = time.time()
        y = stdz(w[idx])
        Gs = G[idx]
        f = Gs.mean(0) / 2
        keep = np.flatnonzero(np.minimum(f, 1 - f) >= 0.01)
        tcols = keep[:L_TEST]; hcols = keep[L_TEST:L_TEST + L_HO]
        Lt, Lh = len(tcols), len(hcols)
        # pedigree predictions y'Ky/n for this sample (full depth / referenced to the panel seeding)
        pred = {}
        for nm, PP in (("full", P), ("panel", PD)):
            pred[nm] = np.nan if PP is None else float(y @ ped_grm(PP, idx) @ y / n)
        # ---- GRMs
        X = zblock(Gs, tcols)
        Sx = (X @ X.T).astype(np.float64)
        prev = 0; S = np.zeros((n, n))
        for lg in BLOCKS:
            m = min(lg, Lh)
            if m > prev:
                S += grm_sum(Gs, hcols[prev:m])
            prev = m
        del Gs
        Lh50 = prev
        A_ho = S / Lh50
        A_all = (Sx + S) / (Lt + Lh50); del Sx, S
        ev_all, U_all = eig_desc(A_all)
        UX_all = U_all.T @ X.astype(np.float64)
        del A_all
        ev_ho, U_ho = eig_desc(A_ho)
        UX_ho = U_ho.T @ X.astype(np.float64)
        # ---- single-marker tests
        out, hs = gwas_methods(y, X, U_all, ev_all, UX_all, U_ho, ev_ho, UX_ho)
        lines = []
        for m in GW_METHODS:
            st = out[m]
            lines.append(f"{pre} {n} {m} {Lt} {Lh50} {st['mean']:.4f} {st['lgc']:.4f} "
                         f"{st['c'][0]} {st['c'][1]} {st['c'][2]} {Lt*THR[0]:.3g} {Lt*THR[1]:.3g} {Lt*THR[2]:.3g} "
                         f"{st['cgc'][0]} {st['cgc'][1]} {st['cgc'][2]} {st['mx']:.2f} "
                         f"{hs.get(m, np.nan):.4f} {pred['full']:.4f} {pred['panel']:.4f} "
                         f"{ex['NR2_ped']:.3f} {ex['NR2_pedD']:.3f} {ex['NR2_mk']:.3f} {ex['Ne_ped']:.1f}")
        wr(F_GWAS, "\n".join(lines))
        del UX_all, UX_ho, X, U_all, ev_all
        # ---- heritability (GRM of the further markers)
        r = estimators(A_ho, ev_ho, U_ho, y)
        vals = " ".join(f"{r[c]:.5g}" if not c.startswith("bnd") else str(r[c]) for c in H2COLS)
        wr(F_H2, f"{pre} {n} {Lh50} {vals} {ex['Ne_ped']:.1f}")
        del A_ho, U_ho
        print(f"{tag(t)} TE={TE} n={n} Lt={Lt} Lho={Lh50} analysed {time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------ main loop
def run_task(t):
    t0 = time.time()
    rng = np.random.default_rng(seed_of(t))
    N, rho, s = t["N"], t["rho"], t["s"]
    sig = np.sqrt(VSTAR * (1 - rho) / 2)
    w = rng.standard_normal(N) * np.sqrt(VSTAR)
    P = None
    if t["kin"]:
        P = np.zeros((N, N), np.float32); np.fill_diagonal(P, 0.5)
        a0 = float(P.mean(dtype=np.float64)); P -= np.float32(a0); P /= np.float32(1 - a0)
    Gt = None; age_t = 0
    hist = deque(maxlen=max(DEPTHS)); whist = deque(maxlen=max(DEPTHS) + 1); whist.append(w.copy())
    Ge = None; PD = None; dlist = deque(maxlen=10); diag = dict(minz=np.nan, fclip=np.nan, rho_real=np.nan, maxcount=0)
    TEs = sorted(t["TE"]); Tmax = TEs[-1]
    for g in range(Tmax + 1):
        if g % t["reseed"] == 0:
            Gt = init_panel(N, t["Ltraj"], rng); age_t = 0
        for TE in TEs:
            if g == TE - t["delta"]:
                Ge = init_panel(N, t["Lseed"], rng)
                if t["kin"]:
                    PD = np.zeros((N, N), np.float32); np.fill_diagonal(PD, 0.5)
                    a0 = float(PD.mean(dtype=np.float64)); PD -= np.float32(a0); PD /= np.float32(1 - a0)
        if g % 10 == 0 or g in TEs:
            nr2_mk, H_t = pop_stats(w, Gt)
            seg = float((Gt.min(0) != Gt.max(0)).mean())
            yv = stdz(w)
            rec = dict(NR2_ped=np.nan, Ne_ped=np.nan)
            sm = ["nan"] * 9 + ["nan"] * 8
            if P is not None:
                rec["NR2_ped"] = nr2_ped(P, w)
                rec["Ne_ped"] = 1 / (2 * np.mean(dlist)) if len(dlist) else np.nan
                si = np.sort(rng.choice(N, NSAMP_TRAJ, replace=False))
                sp = spec_stats(ped_grm(P, si), stdz(w[si]))
                sm = [f"{sp['excess']:.4f}", f"{sp['num']:.4g}", f"{sp['msq']:.4g}", f"{sp['f025']:.4f}",
                      f"{sp['f0625']:.4f}", f"{sp['share1']:.3f}", f"{sp['share10']:.3f}",
                      f"{sp['cor'][0]:.3f}", f"{sp['cor'][1]:.3f}"] + [f"{v:.2f}" for v in sp["ev"][[0, 1, 2, 4, 9]]] \
                     + [f"{sp['cor'][2]:.3f}", "%.3f" % float(np.max(sp['cor'])), f"{int(np.argmax(sp['cor'])) + 1}"]
            ep = ["nan", "nan", "nan"]
            if Ge is not None:
                nr2e, He = pop_stats(w, Ge)
                ep = [f"{nr2e:.3f}", f"{He:.5f}", f"{nr2_ped(PD, w):.3f}" if PD is not None else "nan"]
            skew = float(((yv) ** 3).mean())
            wr(F_TRAJ, f"{tag(t)} {g} {rec['NR2_ped']:.3f} {rec['Ne_ped']:.1f} {nr2_mk:.3f} {H_t:.5f} {seg:.4f} {age_t} "
                       f"{w.var():.4f} {skew:.3f} {diag['minz']:.3f} {diag['fclip']:.2e} {diag['rho_real']:.4f} "
                       f"{diag['maxcount']} " + " ".join(sm) + " " + " ".join(ep))
            if g % 50 == 0 and g > 0:
                parts = []
                for D in DEPTHS:
                    if len(hist) >= D:
                        c = contributions(hist, D, N)
                        top = np.argsort(c)[::-1][:10]
                        Fd = descend(hist, D, top, N)
                        f10 = Fd.sum(1)
                        parts.append(f"D={D} Neff_anc={1 / (c ** 2).sum():.1f} top1={c[top[0]]:.4f} "
                                     f"top10={c[top].sum():.4f} corr_top10share_w={np.corrcoef(f10, w)[0, 1]:.3f} "
                                     f"wz_top10anc={np.mean(stdz(whist[-(D + 1)])[top]):.2f}")
                if parts:
                    wr(F_CLAN, f"{tag(t)} {g} " + " | ".join(parts))
        if g in TEs:
            ex = dict(NR2_ped=nr2_ped(P, w) if P is not None else np.nan,
                      NR2_pedD=nr2_ped(PD, w) if PD is not None else np.nan,
                      NR2_mk=pop_stats(w, Ge)[0], Ne_ped=1 / (2 * np.mean(dlist)) if len(dlist) else np.nan)
            print(f"{tag(t)} reached {g} after {time.time() - t0:.0f}s; waiting for analysis slot", flush=True)
            with Slot():
                endpoint(t, g, w, Ge, P, PD, ex, rng)
            Ge = None; PD = None
        if g == Tmax:
            break
        w, pm, pf, diag = step(w, rho, sig, rng, s, t["pairing"])
        if P is not None:
            P, a = kin_update(P, pm, pf); dlist.append(a)
        if PD is not None:
            PD, _ = kin_update(PD, pm, pf)
        Gt = transmit(Gt, pm, pf, rng); age_t += 1
        if Ge is not None:
            Ge = transmit(Ge, pm, pf, rng)
        hist.append((pm.astype(np.int32), pf.astype(np.int32))); whist.append(w.copy())
        if g % 500 == 0:
            print(f"{tag(t)} gen {g} {time.time() - t0:.0f}s", flush=True)
    print(f"{tag(t)} finished {time.time() - t0:.0f}s", flush=True)


HEAD_TRAJ = """# elite_equilibrium trajectories, one line per run every 10 generations. Columns:
#  N rho s pairing rep : population size, mates' wealth-correlation parameter, fertility gradient, pairing, replicate
#  gen       generation
#  NR2_ped   N x expected mean over unlinked markers of Corr(w, g)^2 = y'Ky/N, K = expected GRM from the pedigree
#            kinship (relative to the current population; 'infinitely many markers'); nan if no kinship tracked
#  Ne_ped    1/(2 x mean per-generation loss of heterozygosity over the last 10 generations), from the kinship
#  NR2_mk    N x mean over segregating markers of the trajectory panel of Corr(w, g)^2
#  H_mk      mean 2p(1-p) of the trajectory panel;  seg_mk  fraction of its markers segregating
#  age_mk    generations since the trajectory panel was seeded (re-seeded every 'reseed' generations)
#  Vw skew_w  variance and skewness of wealth;  minz  smallest standardized midparent wealth among couples (last gen)
#  fclip     fraction of couples whose weight 1 + s z was raised to the floor 0.05 (last generation)
#  rho_real  realized correlation of mates' wealth (last generation);  maxkids  largest number of children of a couple
#  Random sample of 2000 individuals, pedigree GRM K_s (centred in the sample, unit mean diagonal), y = sample wealth
#  standardized:
#  exc       y'K_s y/n - 1 (= expected mean chi^2 - 1 of an uncorrected GWAS of this sample with infinitely many markers)
#  num       mean over pairs i != j of y_i y_j K_ij;  msq  mean over pairs of K_ij^2
#  f025 f0625  fraction of pairs with K_ij > 0.025 / > 0.0625
#  share1 share10  fraction of exc carried by the top 1 / top 10 eigenvectors of K_s ((l_k - 1)(u_k'y)^2 / sum)
#  c1 c2     |Corr(u_k, y)| for eigenvectors 1, 2;  l1 l2 l3 l5 l10  eigenvalues 1, 2, 3, 5, 10 of K_s
#  c3 cmax kmax  |Corr(u_3, y)|, largest |Corr(u_k, y)| over k <= 10 and its k
#  NR2_ep H_ep NR2_pedD : end-point panel (seeded 'delta' generations before an end point): N mean R^2 over its
#            segregating markers, its mean 2p(1-p), and NR2_ped computed with kinship referenced to the seeding time
N rho s pairing rep gen NR2_ped Ne_ped NR2_mk H_mk seg_mk age_mk Vw skew_w minz fclip rho_real maxkids exc num msq f025 f0625 share1 share10 c1 c2 l1 l2 l3 l5 l10 c3 cmax kmax NR2_ep H_ep NR2_pedD"""

HEAD_CLAN = """# elite_equilibrium lineage structure, every 50 generations. For each depth D (generations back):
#  Neff_anc  1 / sum of squared expected genetic contributions of the individuals of generation gen-D to the current
#            population (effective number of ancestors);  top1 top10  contribution of the largest 1 / 10 ancestors
#  corr_top10share_w  correlation, over current individuals, of wealth with the fraction of the genome expected from
#            those 10 ancestors;  wz_top10anc  mean standardized wealth of those 10 ancestors in their own generation"""

HEAD_GWAS = """# elite_equilibrium single-marker tests at end points. One line per (run, end point, n, method). Columns:
#  N rho s pairing rep TE : setting, replicate, end-point generation
#  n method  sample size; raw, PC10_all (10 top PCs of the GRM from tested + further markers), LMM_all, LMM_ho (LMM
#            with the GRM from all markers / from the further markers only)
#  Lt Lho    tested / further markers (sample MAF >= 0.01; panel seeded 'delta' generations before TE)
#  meanchi2 lamGC obs3 obs5 obs8 exp3 exp5 exp8 maxchi2 : as gwas_equilibrium.py; gc3 gc5 gc8 = counts after
#            dividing chi^2 by lamGC of the same method and sample
#  h2ML      ML h2 of the LMM (LMM methods only)
#  pred_full pred_panel : y'K y/n for the sample, K = pedigree GRM with full depth / referenced to the panel seeding
#  NR2_ped NR2_pedD NR2_mk Ne_ped : population values at TE (see traj header; NR2_mk = end-point panel)
N rho s pairing rep TE n method Lt Lho meanchi2 lamGC obs3 obs5 obs8 exp3 exp5 exp8 gc3 gc5 gc8 maxchi2 h2ML pred_full pred_panel NR2_ped NR2_pedD NR2_mk Ne_ped"""

HEAD_H2 = f"""# elite_equilibrium SNP heritability at end points (estimators of h2_equilibrium.py), whole sample, GRM from the
#  further markers (L used, sample MAF >= 0.01). One line per (run, TE, n).
N rho s pairing rep TE n L {' '.join(H2COLS)} Ne_ped"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--header", action="store_true")
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    T = tasks()
    if a.list:
        for i, t in enumerate(T):
            print(i, tag(t), t["TE"], t["delta"])
    elif a.header:
        for fn, h in ((F_TRAJ, HEAD_TRAJ), (F_CLAN, HEAD_CLAN), (F_GWAS, HEAD_GWAS), (F_H2, HEAD_H2)):
            with open(fn, "w") as fo:
                fo.write(f"# {time.ctime()}\n" + h + "\n")
    else:
        run_task(T[a.task])
