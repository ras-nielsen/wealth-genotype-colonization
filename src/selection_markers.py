"""Wealth-dependent fertility and the wealth-genotype association (Fig. selection, Sec. 2.4, App. D).

Model: newsims.step (V_n = 2 at s = 0; pair weights max(0.05, 1 + s (m^w - mean)/sd)).
Colonist elite f = 0.1 with w = pi = 1, residents w = pi = 0, F_ST,0 = 0.01 at all L = 300 markers
(newsims.init_markers), N = 10^4, rho = 0.9, shock sd sqrt(f(1-f)(1-rho)/2), T = 400 generations,
s in {0, 0.02, 0.05, 0.1}, 20 seeds per s. Pairing (env PAIRING): "mixture" (the model of the paper:
a fraction rho of pairs matched on wealth rank, the rest at random) or "noisy" (newsims.pair_noisy).
Per generation: mean and SD of colonist ancestry pi, Corr(w, pi), mean over markers of Corr(w, g)^2.
Long-run level: mean of Corr(w, g)^2 over generations 250-400.
N_e: least-squares fit through the origin of log(H_t/H_150) = (t-150) log(1 - 1/(2 N_e)), t = 150..400,
H_t = mean over markers of 2p(1-p).
Run:  PAIRING=mixture python selection_markers.py ; PAIRING=noisy python selection_markers.py ;
      python selection_markers.py --plot   (figure from both saved runs)
Outputs (RESULTS_DIR, default .): selection_markers_<pairing>.txt / _runs.npz, fig_selection_fertility.pdf
"""
import os, sys
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from newsims import step, init_markers, floor_r2

N, L, F0, F, RHO, T = 10000, 300, 0.01, 0.1, 0.9, 400
S = (0.0, 0.02, 0.05, 0.1)
SEEDS = range(20)
T_EQ, T_NE = 250, 150
PAIRING = os.environ.get("PAIRING", "mixture")
OUT = os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))) + "/"
NCORES = int(os.environ.get("N_CORES", min(8, os.cpu_count())))


def run(args):
    s, k = args
    rng = np.random.default_rng(7000 + 100 * k + int(round(10 * s)))
    G, isB, _ = init_markers(N, L, F0, F, rng)
    w = isB.astype(float); pi = w.copy()
    sig = np.sqrt(F * (1 - F) * (1 - RHO) / 2)
    rec = np.empty((T + 1, 5))  # pibar, sd_pi, corr(w,pi), mean R^2, H
    for t in range(T + 1):
        vg = G.var(0); seg = vg > 0
        cov = (w - w.mean()) @ (G[:, seg] - G[:, seg].mean(0)) / N
        r2 = (cov ** 2 / (w.var() * vg[seg])).mean()
        p = G.mean(0) / 2
        cwp = np.corrcoef(w, pi)[0, 1] if pi.std() > 1e-12 else np.nan
        rec[t] = pi.mean(), pi.std(), cwp, r2, (2 * p * (1 - p)).mean()
        if t == T:
            break
        w, G, pi = step(w, G, pi, RHO, sig, rng, s=s, pairing=PAIRING)
    tt = np.arange(T_NE, T + 1) - T_NE
    y = np.log(rec[T_NE:, 4] / rec[T_NE, 4])
    b = (tt * y).sum() / (tt * tt).sum()
    ne = 1 / (2 * (1 - np.exp(b))) if b < 0 else np.inf
    return s, k, rec, ne


def simulate():
    tag = OUT + f"selection_markers_{PAIRING}"
    jobs = [(s, k) for k in SEEDS for s in S]
    res = {}
    with open(tag + ".txt", "w") as fo, Pool(NCORES) as pool:
        fo.write(__doc__ + f"\nPAIRING = {PAIRING}\nper run: s seed Ne_het  N*E[R2] (gens 250-400)\n")
        for s, k, rec, ne in pool.imap_unordered(run, jobs):
            res[(s, k)] = (rec, ne)
            fo.write(f"s={s:g} seed={k} Ne_het={ne:.0f} N*E[R2]={N * rec[T_EQ:, 3].mean():.2f}\n"); fo.flush()
        recs = {s: np.array([res[(s, k)][0] for k in SEEDS]) for s in S}
        nes = {s: np.array([res[(s, k)][1] for k in SEEDS]) for s in S}
        se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
        fo.write("\nsummary (mean +- s.e. over seeds)\n")
        fo.write("s     Ne_het          N*E[R2] sim       N*E[R2] Eq.floor(Ne=N)\n")
        for s in S:
            eq = N * recs[s][:, T_EQ:, 3].mean(1)
            fo.write(f"{s:<5g} {nes[s].mean():8.0f} +- {se(nes[s]):5.0f}   {eq.mean():7.2f} +- {se(eq):5.2f}   "
                     f"{N * floor_r2(N, RHO, N):8.2f}\n")
        for s in S:
            m = recs[s].mean(0)
            fo.write(f"s={s:g}: pibar at t=5,10,20,50,100: " + ", ".join(f"{m[t, 0]:.3f}" for t in (5, 10, 20, 50, 100))
                     + "; RMS R at t=0,5,10,20,50,100,400: "
                     + ", ".join(f"{np.sqrt(m[t, 3]):.4f}" for t in (0, 5, 10, 20, 50, 100, 400)) + "\n")
    np.savez(tag + "_runs.npz", **{f"rec_s{s:g}": recs[s] for s in S}, **{f"ne_s{s:g}": nes[s] for s in S})
    print(open(tag + ".txt").read().split("summary")[1])


def plot():
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    R = {p: np.load(OUT + f"selection_markers_{p}_runs.npz") for p in ("mixture", "noisy")}
    cols = {0.0: "#555555", 0.02: "#8ab17d", 0.05: "#2a6f97", 0.1: "#c1121f"}
    t = np.arange(T + 1)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8))
    axA, axB, axC, axD = axs.ravel()
    rm = {s: R["mixture"][f"rec_s{s:g}"] for s in S}
    for s in S:
        c = cols[s]; m = rm[s].mean(0)
        axA.plot(t, m[:, 0], color=c, lw=1.8, label=rf"$s={s:g}$")
        axA.plot(t, m[:, 1], color=c, lw=1.2, ls="--")
        cw = np.where(rm[s][:, :, 1] > 1e-6, rm[s][:, :, 2], np.nan)   # undefined once all ancestries are equal
        ok = np.isfinite(cw).sum(0) >= len(SEEDS) // 2
        axB.plot(t[ok], np.nanmean(cw[:, ok], 0), color=c, lw=1.8, label=rf"$s={s:g}$")
        for ax, p in ((axC, "mixture"), (axD, "noisy")):
            rec = R[p][f"rec_s{s:g}"]
            ax.semilogy(t, np.sqrt(rec[:, :, 3].mean(0)), color=c, lw=1.6, label=rf"$s={s:g}$")
            lvl = floor_r2(N, RHO, N) if s == 0 else rec[:, T_EQ:, 3].mean()
            ax.axhline(np.sqrt(lvl), color=c, lw=0.9, ls=":")
    axA.plot([], [], "k-", lw=1.8, label=r"mean $\bar\pi_t$"); axA.plot([], [], "k--", lw=1.2, label=r"SD of $\pi$")
    axA.set_ylabel("colonist ancestry"); axA.set_title("Colonist ancestry: mean and spread")
    axB.set_ylabel(r"$\mathrm{Corr}(w, \pi)$"); axB.set_title("Wealth–ancestry correlation")
    axC.set_title("Wealth–genotype correlation, rank matching")
    axD.set_title("Wealth–genotype correlation, stochastic rank matching")
    lo = min(axC.get_ylim()[0], axD.get_ylim()[0]); hi = max(axC.get_ylim()[1], axD.get_ylim()[1])
    for ax in (axC, axD):
        ax.set_ylabel(r"RMS $\mathrm{Corr}(w, g_\ell)$"); ax.set_ylim(lo, hi)
    for ax in (axA, axB, axC, axD):
        ax.set_xlabel("generations since merger, $t$")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8)
    axA.set_ylim(0, 1.02); axB.set_ylim(0, 1.02)
    fig.tight_layout(); fig.savefig(OUT + "fig_selection_fertility.pdf"); plt.close(fig)


if __name__ == "__main__":
    if "--plot" in sys.argv:
        plot()
    else:
        simulate()
