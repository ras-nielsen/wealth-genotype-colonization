"""Sec. 2.4 / App. D: the settings of Fig. selection (selection_markers.py) run to 4,000 generations, to check whether
the level averaged over generations 250-400 is an equilibrium.

Setting as selection_markers.py: N = 10^4, rho = 0.9, colonist elite f = 0.1 (w = pi = 1, residents 0), F_ST,0 = 0.01
at L = 300 markers (newsims.init_markers), shock sd sqrt(f(1-f)(1-rho)/2), s in {0, 0.02, 0.05, 0.1}, rank matching
("mixture") and stochastic rank matching ("noisy"); one generation = elite_equilibrium.step; 4 replicates.
Every 10 generations: NR2_ped (N x expected mean over unlinked markers of Corr(w, g)^2 from the pedigree kinship,
founders unrelated) and N_e from the per-generation loss of heterozygosity; N mean R^2 of the L = 300 panel, of a
2,000-marker panel re-seeded every 400 generations, and of a 20,000-marker panel seeded before the end points
1,000-4,000; ancestry mean, SD and correlation with wealth.
Output (RESULTS_DIR/checks/): fig3_longrun_traj.txt (cluster run: --header, then --task i for each task in --list),
fig3_longrun_summary.txt (--summary; compares with RESULTS_DIR/figures/selection_markers_<pairing>.txt).
"""
import os, sys, time, argparse
from collections import deque
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, HERE)
from newsims import init_markers
from elite_equilibrium import step, kin_update, nr2_ped, init_panel
from gwas_equilibrium import transmit, pop_stats

OUT = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
F_TRAJ = os.path.join(OUT, "fig3_longrun_traj.txt")
F_SUM = os.path.join(OUT, "fig3_longrun_summary.txt")
N, L, F0, F, RHO = 10000, 300, 0.01, 0.1, 0.9
S = (0.0, 0.02, 0.05, 0.1)
PAIRINGS = ("mixture", "noisy")
REPS = range(4)
TMAX = int(os.environ.get("F3_TMAX", 4000))
TES = tuple(t for t in (1000, 2000, 3000, 4000) if t <= TMAX)
L_TRAJ, RESEED, L_EP = 2000, 400, 20000


def tasks():
    return [dict(s=s, pairing=p, rep=r) for r in REPS for p in PAIRINGS for s in S]


def fresh_kin(n):
    P = np.zeros((n, n), np.float32); np.fill_diagonal(P, 0.5)
    a0 = float(P.mean(dtype=np.float64)); P -= np.float32(a0); P /= np.float32(1 - a0)
    return P


def stats(w, G):
    if G is None:
        return np.nan, np.nan, np.nan
    seg = float((G.min(0) != G.max(0)).mean())
    if seg == 0:
        return np.nan, 0.0, 0.0
    nr2, H = pop_stats(w, G)
    return nr2, H, seg


def run_task(t):
    s, pairing, rep = t["s"], t["pairing"], t["rep"]
    delta = 300 if (pairing == "mixture" and s >= 0.05) else 600
    rng = np.random.default_rng([31, int(round(1000 * s)), PAIRINGS.index(pairing), rep])
    G3, isB, _ = init_markers(N, L, F0, F, rng)
    w = isB.astype(float); pi = w.copy()
    sig = np.sqrt(F * (1 - F) * (1 - RHO) / 2)
    P = fresh_kin(N); PD = None; Ge = None; Gt = None; age_t = 0
    dl = deque(maxlen=10); rho_real = np.nan; t0 = time.time()
    pre = f"{s:g} {pairing} {rep}"
    for g in range(TMAX + 1):
        if g % RESEED == 0:
            Gt = init_panel(N, L_TRAJ, rng); age_t = 0
        for TE in TES:
            if g == TE - delta:
                Ge = init_panel(N, L_EP, rng); PD = fresh_kin(N)
        if g % 10 == 0:
            a = float(np.mean(dl)) if dl else np.nan
            f3 = stats(w, G3); ft = stats(w, Gt)
            ep = ["nan"] * 4
            if Ge is not None:
                e = stats(w, Ge)
                ep = [f"{e[0]:.3f}", f"{e[1]:.5f}", f"{nr2_ped(PD, w):.3f}", f"{g - (min(T for T in TES if T >= g) - delta)}"]
            cwp = np.corrcoef(w, pi)[0, 1] if pi.std() > 1e-12 else np.nan
            with open(F_TRAJ, "a") as fo:
                fo.write(f"{pre} {g} {nr2_ped(P, w):.3f} {a:.6g} {1 / (2 * a) if a > 0 else np.nan:.1f} "
                         f"{f3[0]:.3f} {f3[1]:.5f} {f3[2]:.4f} {ft[0]:.3f} {ft[1]:.5f} {age_t} "
                         + " ".join(ep) + f" {pi.mean():.4f} {pi.std():.4f} {cwp:.4f} {rho_real:.4f}\n")
        if g in TES:
            Ge = None; PD = None
        if g == TMAX:
            break
        w, pm, pf, diag = step(w, RHO, sig, rng, s, pairing)
        rho_real = diag["rho_real"]
        P, a = kin_update(P, pm, pf); dl.append(a)
        if PD is not None:
            PD, _ = kin_update(PD, pm, pf)
        G3 = transmit(G3, pm, pf, rng); Gt = transmit(Gt, pm, pf, rng); age_t += 1
        if Ge is not None:
            Ge = transmit(Ge, pm, pf, rng)
        pi = (pi[pm] + pi[pf]) / 2
        if g % 250 == 0:
            print(f"{pre} gen {g} {time.time() - t0:.0f}s", flush=True)
    print(f"{pre} finished {time.time() - t0:.0f}s", flush=True)


HEAD = """# fig3_longrun trajectories (Fig. selection settings: N=1e4, rho=0.9, f=0.1, F_ST=0.01 at L=300, multinomial offspring).
# One line per run every 10 generations. Columns:
#  s pairing rep : fertility gradient, pairing (mixture = rank matching of the model; noisy = noisy rank matching), replicate
#  gen        generations since the merger
#  NR2_ped    N x expected mean over unlinked markers of Corr(w,g)^2 from the pedigree kinship (founders unrelated)
#  a10 Ne_ped mean per-generation loss of heterozygosity over the last 10 generations (pedigree); 1/(2 a10)
#  NR2_f3 H_f3 seg_f3 : Fig. selection marker panel (L=300, F_ST=0.01 at the merger, never re-seeded): N x mean over segregating
#             markers of Corr(w,g)^2, mean 2p(1-p), fraction of markers segregating
#  NR2_tr H_tr age_tr : trajectory panel (2000 markers, re-seeded every 400 generations): N mean R^2, mean 2p(1-p), age
#  NR2_ep H_ep NR2_pedD age_ep : end-point panel (20000 markers seeded delta generations before an end point at
#             1000/2000/3000/4000), its N mean R^2 and mean 2p(1-p); NR2 from kinship referenced to its seeding time; age
#  pibar sd_pi corr_w_pi : mean and SD of colonist ancestry, Corr(wealth, ancestry)
#  rho_real   realized correlation of mates' wealth in the last pairing
s pairing rep gen NR2_ped a10 Ne_ped NR2_f3 H_f3 seg_f3 NR2_tr H_tr age_tr NR2_ep H_ep NR2_pedD age_ep pibar sd_pi corr_w_pi rho_real"""


def summary():
    import pandas as pd
    d = pd.read_csv(F_TRAJ, sep=r"\s+", comment="#")
    fig3 = {}   # Fig. selection values: mean +- s.e. over 20 runs of N x mean R^2 (gens 250-400), Ne_het
    figdir = os.path.join(os.environ.get("RESULTS_DIR", "."), "figures")
    for p in PAIRINGS:
        fn = os.path.join(figdir, f"selection_markers_{p}.txt")
        if os.path.exists(fn):
            lines = open(fn).read().split("summary")[1].splitlines()
            for ln in lines:
                x = ln.split()
                if len(x) >= 7 and x[0].replace(".", "").isdigit():
                    fig3[(float(x[0]), p)] = (float(x[4]), float(x[6]), float(x[1]))
    se = lambda x: np.std(x, ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan
    win = lambda g, lo, hi: (g >= lo) & (g <= hi)
    out = []
    out.append("# fig3_longrun summary. Per (s, pairing): values are means over replicates +- standard error over\n"
               "# replicates of each replicate's time average over the stated generation window (gen sampled every 10).\n"
               "# NR2 = N x mean over markers of the squared wealth-genotype correlation (Fig. selection dotted line = sqrt(NR2/N)).\n"
               "# fig3_pub: Fig. selection value (selection_markers.py, 20 runs, L = 300 panel, gens 250-400) +- s.e.; Ne_het_pub likewise.\n"
               "# ped = pedigree kinship (infinitely many markers, founders unrelated); f3 = Fig. selection marker panel (L=300);\n"
               "# tr = trajectory panel (2000 markers re-seeded every 400 gens); Ne = 1/(2 x mean per-generation loss of\n"
               "# heterozygosity) from the pedigree over the window; z = (ped 1000-4000 - fig3_pub)/sqrt(se1^2+se2^2).\n")
    for p in PAIRINGS:
        for s in S:
            x = d[(d.s == s) & (d.pairing == p)]
            reps = sorted(x.rep.unique())
            if not reps:
                continue
            def m(col, lo, hi):
                v = np.array([x[(x.rep == r) & win(x.gen, lo, hi)][col].mean() for r in reps])
                return v.mean(), se(v), v
            def ne(lo, hi):
                v = np.array([1 / (2 * x[(x.rep == r) & win(x.gen, lo + 10, hi)]["a10"].mean()) for r in reps])
                return v.mean(), se(v)
            gmax = int(x.gen.max())
            r = {k: m("NR2_ped", *w_) for k, w_ in (("p250", (250, 400)), ("pL", (1000, 4000)), ("pA", (1000, 2500)),
                                                     ("pB", (2500, 4000)))}
            f3 = m("NR2_f3", 250, 400); trL = m("NR2_tr", 1000, 4000)
            nE, nL = ne(150, 400), ne(1000, 4000)
            def ne_het(r):   # selection_markers.py fit on the L = 300 panel, t = 150..400 (every 10 gens here)
                y_ = x[(x.rep == r) & win(x.gen, 150, 400)]
                if len(y_) < 2:
                    return np.nan
                tt = y_.gen.values - 150.0; yy = np.log(y_.H_f3.values / y_.H_f3.values[0])
                b = (tt * yy).sum() / (tt * tt).sum()
                return 1 / (2 * (1 - np.exp(b))) if b < 0 else np.inf
            nH = np.array([ne_het(r) for r in reps])
            pub = fig3.get((s, p), (np.nan, np.nan, np.nan))
            z = (r["pL"][0] - pub[0]) / np.hypot(r["pL"][1], pub[1])
            out.append(f"s={s:g} {p} reps={len(reps)} gmax={gmax}\n"
                       f"  fig3_pub NR2(250-400) = {pub[0]:.2f} +- {pub[1]:.2f}   Ne_het_pub(150-400) = {pub[2]:.0f}\n"
                       f"  this run, f3 panel NR2(250-400) = {f3[0]:.2f} +- {f3[1]:.2f}\n"
                       f"  ped NR2: 250-400 = {r['p250'][0]:.2f} +- {r['p250'][1]:.2f};  1000-4000 = {r['pL'][0]:.2f} +- "
                       f"{r['pL'][1]:.2f};  1000-2500 = {r['pA'][0]:.2f} +- {r['pA'][1]:.2f};  2500-4000 = "
                       f"{r['pB'][0]:.2f} +- {r['pB'][1]:.2f}\n"
                       f"    per replicate 250-400: " + " ".join(f"{v:.1f}" for v in r["p250"][2])
                       + ";  1000-4000: " + " ".join(f"{v:.1f}" for v in r["pL"][2]) + "\n"
                       f"  trajectory-panel NR2(1000-4000) = {trL[0]:.2f} +- {trL[1]:.2f}\n"
                       f"  Ne_het (L = 300 panel, 150-400) = {nH.mean():.0f} +- {se(nH):.0f};  Ne_ped: 150-400 = {nE[0]:.0f} +- {nE[1]:.0f};  1000-4000 = {nL[0]:.0f} +- {nL[1]:.0f}\n"
                       f"  z(ped 1000-4000 vs fig3_pub) = {z:.2f}")
            for TE in TES:
                e = x[x.gen == TE]
                if len(e):
                    out.append(f"  end point {TE}: fresh-panel NR2 = {e.NR2_ep.mean():.2f} +- {se(e.NR2_ep.values):.2f}; "
                               f"ped(ref. seeding) = {e.NR2_pedD.mean():.2f} +- {se(e.NR2_pedD.values):.2f}; "
                               f"ped(full) = {e.NR2_ped.mean():.2f} +- {se(e.NR2_ped.values):.2f}")
    open(F_SUM, "w").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--header", action="store_true")
    ap.add_argument("--summary", action="store_true"); ap.add_argument("--task", type=int)
    a = ap.parse_args()
    if a.list:
        for i, t in enumerate(tasks()):
            print(i, t)
    elif a.header:
        os.makedirs(OUT, exist_ok=True)
        with open(F_TRAJ, "w") as fo:
            fo.write(f"# {time.ctime()}\n" + HEAD + "\n")
    elif a.summary:
        summary()
    else:
        run_task(tasks()[a.task])
