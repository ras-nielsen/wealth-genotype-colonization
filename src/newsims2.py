"""Figure fig_floor.pdf (Fig. floor, Sec. 2.2). Reproduction with Vn = 2 (Ne = N)."""
import os
import numpy as np
import matplotlib.pyplot as plt
from newsims import step, pair, mean_r2, init_markers, lam, floor_r2 as _floor, Ne_of

def floor_r2(N, rho):
    return _floor(N, rho, Ne_of(N, 2))

OUT = os.environ.get("RESULTS_DIR", ".") + "/"
DATA = os.environ.get("DATA_DIR", ".") + "/"

# ---------------- Figure: decay to the mixing-drift equilibrium ----------------
def run_traj(N, rho, fst0, T, L, seed):
    rng = np.random.default_rng(seed)
    G, isB, sgn = init_markers(N, L, fst0, 0.5, rng)
    w = isB.astype(float)
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    out = np.empty(T + 1)
    for t in range(T + 1):
        out[t], _ = mean_r2(w, G)
        if t == T:
            break
        w, G, _ = step(w, G, None, rho, sig, rng)
    return out

T1, L1, N1, F0 = 120, 300, 10000, 0.01
t = np.arange(T1 + 1)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
for rho, col in zip([0.0, 0.9], ["#2a6f97", "#c1121f"]):
    tr = np.mean([run_traj(N1, rho, F0, T1, L1, 11 + i + int(rho * 10)) for i in range(2)], axis=0)
    th = np.sqrt(F0 * lam(rho) ** (2 * t) + floor_r2(N1, rho) * (1 - lam(rho) ** (2 * t)))
    ax1.semilogy(t, np.sqrt(tr), "o", color=col, ms=3, mfc="white", mew=1.0)
    ax1.semilogy(t, th, color=col, lw=1.8, label=rf"$\rho={rho:g}$")
    ax1.axhline(np.sqrt(floor_r2(N1, rho)), color=col, lw=0.8, ls=":")
ax1.set_xlabel("generations since merger, $t$")
ax1.set_ylabel(r"RMS $\mathrm{Corr}(w, g_\ell)$")
ax1.set_title("Decay to the mixing–drift equilibrium")
ax1.legend(frameon=False, fontsize=9)

rr = np.linspace(0, 0.97, 300)
ax2.semilogy(rr, 1 + lam(rr) / (1 - lam(rr) ** 2), "k-", lw=1.8,
             label=r"theory $1+\lambda/(1-\lambda^2)$")
eq = np.load(DATA + "equil.npy", allow_pickle=True).item()
for (N, rho), v in eq.items():
    ax2.plot(rho, N * v, "o" if N == 2000 else "s",
             color="#2a6f97" if N == 2000 else "#c1121f", ms=6, mfc="white", mew=1.4)
ax2.plot([], [], "o", color="#2a6f97", mfc="white", label=r"sim, $N=2{,}000$")
ax2.plot([], [], "s", color="#c1121f", mfc="white", label=r"sim, $N=10^4$")
ax2.set_xlabel(r"assortment strength $\rho$")
ax2.set_ylabel(r"$N\,\mathrm{E}[R^2]_\infty$")
ax2.set_title("Equilibrium level versus assortment")
ax2.legend(frameon=False, fontsize=9)
for ax in (ax1, ax2):
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout(); fig.savefig(OUT + "fig_floor.pdf"); plt.close(fig)
print("fig_floor done")
