"""Figures fig_am.pdf (Fig. am, Sec. 2.3), fig_chi_h2.pdf (Fig. chih2, Sec. 2.8) and app_fst0_corr.pdf
(Fig. appcorr, App. B): closed-form curves and the simulated points shown in them.
"""
import os
import numpy as np
import matplotlib.pyplot as plt

OUT = os.environ.get("RESULTS_DIR", ".") + "/"

# ---------- analytics ----------
def lam(rho):
    return (1 + rho) / 2

def Vpi_t(rho, t):
    """Closed-form Var(pi)_t; Vpi_0 = 1/4. Valid for rho != sqrt(2)-1."""
    t = np.asarray(t, float)
    L2 = lam(rho) ** 2
    d = rho ** 2 + 2 * rho - 1
    if abs(d) < 1e-10:
        return (0.25 + rho * t / 4) * 0.5 ** t
    A = rho / (2 * d)
    return A * L2 ** t + (0.25 - A) * 0.5 ** t

def corr_wg(rho, fst0, t):
    """Corr(w, g) for an equal merger under Mendelian transmission (paper Eq. Rt);
    fst0 is the two-population F_ST between founders (Reynolds et al. 1983 form). For t >= 1 the two alleles of an
    individual come from different parents, so Var(g) = 2 pbar qbar
    + 2 rho delta^2 c_{t-1}^2 / V_w*; at t = 0, R_0 = sqrt(fst0)."""
    t = np.asarray(t, float)
    L = lam(rho)
    tt = np.maximum(t, 1.0)
    R = np.sqrt(2 * fst0) * L ** tt / np.sqrt((2 - fst0) + rho * fst0 * L ** (2 * tt - 2))
    return np.where(t == 0, np.sqrt(fst0), R)

# ---------- individual-based simulation ----------
def make_loci(fst0, L, rng):
    pbar = rng.uniform(0.3, 0.7, L)
    sgn = rng.choice([-1.0, 1.0], L)
    delta = sgn * np.sqrt(4 * pbar * (1 - pbar) * fst0 / (2 - fst0))
    return pbar - delta / 2, pbar + delta / 2   # pA, pB

def draw_genotypes(pi, pA, pB, rng):
    N, L = len(pi), len(pA)
    g = np.zeros((N, L), dtype=np.int8)
    for _ in range(2):  # two allele copies
        anc = rng.random((N, L)) < pi[:, None]
        p = np.where(anc, pB[None, :], pA[None, :])
        g += (rng.random((N, L)) < p)
    return g

def simulate(rho, T=40, n_pairs=10000, fst0=None, L=100, meas=None, seed=0):
    r = np.random.default_rng(seed)
    N = 2 * n_pairs
    w = np.repeat([0.0, 1.0], N // 2)
    pi = w.copy()
    idx = r.permutation(N)
    w, pi = w[idx], pi[idx]
    sig_eps = np.sqrt(0.25 * (1 - rho) / 2)
    if fst0 is not None:
        pA, pB = make_loci(fst0, L, r)
        # founders: two independent allele copies from their group's frequencies;
        # thereafter genotypes change only by Mendelian transmission
        G = draw_genotypes(pi, pA, pB, r)
    meas = set(meas or [])
    A = np.empty(T + 1)
    Rpi = np.empty(T + 1)
    mk = {}
    for t in range(T + 1):
        c = np.cov(w, pi)[0, 1]
        A[t] = c / (w.std() * 0.5)
        Rpi[t] = c / (w.std() * pi.std()) if pi.std() > 0 else np.nan
        if t in meas and fst0 is not None:
            g = G
            wc = (w - w.mean()) / w.std()
            gc = g - g.mean(0)
            corr = (wc @ gc / N) / g.std(0) * np.sign(pB - pA)
            mk[t] = (corr.mean(),)
        if t == T:
            break
        perm = r.permutation(N)
        moms = perm[:n_pairs][np.argsort(w[perm[:n_pairs]], kind="stable")]
        dads = perm[n_pairs:][np.argsort(w[perm[n_pairs:]], kind="stable")]
        k = int(round(rho * n_pairs))
        mask = np.zeros(n_pairs, bool)
        mask[r.choice(n_pairs, size=k, replace=False)] = True
        mi = np.empty(n_pairs, int); di = np.empty(n_pairs, int)
        mi[mask], di[mask] = moms[mask], dads[mask]
        mi[~mask] = moms[~mask]
        di[~mask] = r.permutation(dads[~mask])
        # offspring numbers multinomial over pairs (Vn = 2, Ne = N)
        par = np.repeat(np.arange(n_pairs), r.multinomial(N, np.full(n_pairs, 1 / n_pairs)))
        pm, pf = mi[par], di[par]
        w = (w[pm] + w[pf]) / 2 + sig_eps * r.standard_normal(N)
        pi = (pi[pm] + pi[pf]) / 2
        if fst0 is not None:
            G = ((r.random((N, L)) < G[pm] / 2).astype(np.int8)
                 + (r.random((N, L)) < G[pf] / 2).astype(np.int8))
    return A, Rpi, mk

T = 40
t = np.arange(T + 1)

# ---------------- Figure: decay of the association (fig_am.pdf) ----------------
# Left: RMS per-locus wealth-genotype correlation relative to R_0 = sqrt(F_ST,0), equal merger,
# N = 1e4, F_ST,0 = 0.01, L = 300 markers, Vn = 2 (Ne = N), mean of 4 replicates per rho
# (simulation engine of newsims.py, as for fig_floor.pdf). Lines: full expected trajectory
# sqrt(F lambda^2t + E[R^2]_inf (1 - lambda^2t)) / sqrt(F); dashed: founder component lambda^t;
# dotted: mixing-drift equilibrium sqrt(E[R^2]_inf / F).
from newsims import step, init_markers, mean_r2, floor_r2, Ne_of
N_am, F_am, L_am, REP_am = 10000, 0.01, 300, 4

def run_traj_am(rho, seed):
    rng = np.random.default_rng(seed)
    G, isB, _ = init_markers(N_am, L_am, F_am, 0.5, rng)
    w = isB.astype(float)
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    out = np.empty(T + 1)
    for tt in range(T + 1):
        out[tt], _ = mean_r2(w, G)
        if tt == T:
            break
        w, G, _ = step(w, G, None, rho, sig, rng)
    return out

rhos = [0.0, 0.5, 0.8, 0.9, 0.95, 0.99]
colors = plt.cm.viridis(np.linspace(0.9, 0.05, len(rhos)))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for rho, col in zip(rhos, colors):
    r2 = np.mean([run_traj_am(rho, 500 + 10 * i + int(rho * 100)) for i in range(REP_am)], axis=0)
    E_inf = floor_r2(N_am, rho, Ne_of(N_am, 2))
    L2t = lam(rho) ** (2 * t)
    ax1.plot(t, np.sqrt(F_am * L2t + E_inf * (1 - L2t)) / np.sqrt(F_am), color=col, lw=1.8,
             label=rf"$\rho={rho:g}$")
    ax1.plot(t, lam(rho) ** t, color=col, lw=0.9, ls="--")
    ax1.axhline(np.sqrt(E_inf / F_am), color=col, lw=0.8, ls=":")
    ax1.plot(t[::2], np.sqrt(r2[::2]) / np.sqrt(F_am), "o", color=col, ms=4, mfc="white", mew=1.4)
ax1.set_xlabel("generations since merger, $t$")
ax1.set_ylabel(r"RMS $\mathrm{Corr}(w, g_\ell)\,/\,R_0$")
ax1.set_title("Decay of the association")
ax1.plot([], [], "k-", lw=1.8, label=r"$N = 10^4$")
ax1.plot([], [], "k--", lw=0.9, label=r"$N = \infty$ ($\lambda^t$)")
ax1.plot([], [], "k:", lw=0.8, label=r"equilibrium, $N = 10^4$")
ax1.plot([], [], "ko", ms=4, mfc="white", mew=1.4, label=r"simulation, $N = 10^4$")
ax1.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", columnspacing=1.0, handlelength=1.6)
ax1.set_ylim(-0.03, 1.32)
rr = np.linspace(0, 0.999, 400)
ax2.semilogy(rr, np.log(2) / np.log(2 / (1 + rr)), color="k", lw=1.8)
for rho, col in zip(rhos, colors):
    if rho > 0:
        hl = np.log(2) / np.log(2 / (1 + rho))
        ax2.plot(rho, hl, "o", color=col, ms=6)
        ax2.annotate(f"{hl:.0f}", (rho, hl), textcoords="offset points",
                     xytext=(-2, 7), fontsize=8, ha="right")
ax2.axhline(50, color="grey", lw=0.8, ls="--")
ax2.text(0.02, 55, "50 generations", fontsize=8, color="grey")
ax2.set_xlabel(r"assortment strength $\rho$")
ax2.set_ylabel(r"half-life for $N = \infty$ (generations)")
ax2.set_title(r"Half-life of the association, $N = \infty$")
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUT + "fig_am.pdf")
plt.close(fig)

# ---------------- Appendix figure: varying FST0 ----------------
fst0s = [0.01, 0.05, 0.10, 0.20]
fcols = plt.cm.plasma(np.linspace(0.05, 0.75, len(fst0s)))
meas = list(range(0, T + 1, 5))

fig2, axes2 = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
for j, rho in enumerate([0.8, 0.95]):
    for fst0, col in zip(fst0s, fcols):
        _, _, mk = simulate(rho, T=T, n_pairs=10000, fst0=fst0, L=100,
                         meas=meas, seed=int(1000 * rho + 100 * fst0) + 3)
        mt = sorted(mk)
        axes2[j].plot(t, corr_wg(rho, fst0, t), color=col, lw=1.8,
                      label=rf"$F_{{ST,0}}={fst0:g}$")
        axes2[j].plot(mt, [mk[m][0] for m in mt], "o", color=col, ms=4,
                      mfc="white", mew=1.4)
    axes2[j].set_title(rf"$\rho={rho}$")
    axes2[j].set_xlabel("generations since merger, $t$")
axes2[0].set_ylabel(r"$R_t=\mathrm{Corr}(w,g_\ell)$")
axes2[0].legend(frameon=False, fontsize=9)
for ax in axes2:
    ax.spines[["top", "right"]].set_visible(False)
fig2.tight_layout(); fig2.savefig(OUT + "app_fst0_corr.pdf"); plt.close(fig2)
print("figures done")


# ---------------- Figure 4: expected chi-square and apparent SNP h2 ----------------
n_gwas = 500_000
def ncp(rho, fst0, t):
    R2 = corr_wg(rho, fst0, t) ** 2
    return n_gwas * R2 / (1 - R2)

fig4, (axA, axB) = plt.subplots(1, 2, figsize=(11, 4.2))
combos = [(0.8, 0.01), (0.8, 0.10), (0.95, 0.01), (0.95, 0.10)]
ccols = plt.cm.viridis(np.linspace(0.85, 0.1, len(combos)))
for (rho, f), col in zip(combos, ccols):
    axA.semilogy(t, 1 + ncp(rho, f, t), color=col, lw=1.8,
                 label=rf"$\rho={rho}$, $F_{{ST,0}}={f:g}$")
axA.axhline(29.72, color="grey", lw=0.9, ls="--")
axA.text(1, 36, r"genome-wide significance ($p=5\times10^{-8}$)",
         fontsize=8, color="grey")
axA.set_xlabel("generations since merger, $t$")
axA.set_ylabel(r"$\mathrm{E}[\chi^2]$")
axA.set_title("Association test statistic")
axA.legend(frameon=False, fontsize=9)

rho4, F4, T4 = 0.95, 0.01, 400
t4 = np.arange(T4 + 1)
rstar2 = (rho4 ** 2 + 2 * rho4 - 1) / (2 * rho4)
axB.axhline(rstar2, color="k", lw=1.2, ls=":",
            label=r"$L=\infty$ (plateau $r_\ast^2$)")

def h2L(L_, tt):
    s2 = (2 - F4) / (8 * L_ * F4)
    return lam(rho4) ** (2 * tt) / (4 * (Vpi_t(rho4, tt) + s2))

for L_, col in zip([10 ** 6, 10 ** 5, 10 ** 4, 500],
                   plt.cm.viridis([0.1, 0.35, 0.6, 0.8])):
    lab = rf"$L=10^{int(np.log10(L_))}$" if L_ >= 1e4 else rf"$L={L_}$"
    axB.plot(t4, h2L(L_, t4), color=col, lw=1.8, label=lab)

# genotype-based ancestry-predictor simulation, L=500
r4 = np.random.default_rng(11)
n_p = 10000; N4 = 2 * n_p; L4 = 500
w4 = np.repeat([0.0, 1.0], N4 // 2); pi4 = w4.copy()
idx4 = r4.permutation(N4); w4, pi4 = w4[idx4], pi4[idx4]
sig4 = np.sqrt(0.25 * (1 - rho4) / 2)
pb4 = r4.uniform(0.3, 0.7, L4); sg4 = r4.choice([-1.0, 1.0], L4)
dl4 = sg4 * np.sqrt(4 * pb4 * (1 - pb4) * F4 / (2 - F4))
pA4, pB4 = pb4 - dl4 / 2, pb4 + dl4 / 2
# founders: two independent allele copies; thereafter Mendelian transmission
G4 = np.zeros((N4, L4), np.int8)
for _ in range(2):
    G4 += (r4.random((N4, L4)) < np.where((pi4 > 0.5)[:, None], pB4, pA4))
simh2 = {}
for tt in range(T4 + 1):
    if tt % 25 == 0:
        ph = (G4 - 2 * pA4) @ dl4 / (2 * (dl4 ** 2).sum())
        simh2[tt] = np.corrcoef(w4, ph)[0, 1] ** 2
    if tt == T4:
        break
    perm = r4.permutation(N4)
    moms = perm[:n_p][np.argsort(w4[perm[:n_p]], kind="stable")]
    dads = perm[n_p:][np.argsort(w4[perm[n_p:]], kind="stable")]
    k4 = int(round(rho4 * n_p)); msk = np.zeros(n_p, bool)
    msk[r4.choice(n_p, k4, replace=False)] = True
    mi = np.empty(n_p, int); di = np.empty(n_p, int)
    mi[msk], di[msk] = moms[msk], dads[msk]
    mi[~msk] = moms[~msk]; di[~msk] = r4.permutation(dads[~msk])
    par4 = np.repeat(np.arange(n_p), r4.multinomial(N4, np.full(n_p, 1 / n_p)))  # Vn = 2
    pm4, pf4 = mi[par4], di[par4]
    w4 = (w4[pm4] + w4[pf4]) / 2 + sig4 * r4.standard_normal(N4)
    pi4 = (pi4[pm4] + pi4[pf4]) / 2
    G4 = ((r4.random((N4, L4)) < G4[pm4] / 2).astype(np.int8)
          + (r4.random((N4, L4)) < G4[pf4] / 2).astype(np.int8))
ms = sorted(simh2)
axB.plot(ms, [simh2[m] for m in ms], "s", color=plt.cm.viridis(0.8),
         ms=4.5, mfc="white", mew=1.3, label=r"simulation, $L=500$")
axB.set_title("Apparent SNP heritability")
axB.set_xlabel("generations since merger, $t$")
axB.set_ylabel(r"apparent SNP heritability $h^2_{\mathrm{SNP}}(t)$")
axB.set_ylim(0, 1.02)
axB.legend(frameon=False, fontsize=8)
for ax in (axA, axB):
    ax.spines[["top", "right"]].set_visible(False)
fig4.tight_layout(); fig4.savefig(OUT + "fig_chi_h2.pdf"); plt.close(fig4)
