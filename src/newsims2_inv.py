"""Repeated colonization (Fig. invasions, Sec. 2.5, App. E).

Model: one genome of L unlinked biallelic loci. Ancestral resident frequencies
p0 ~ U(0.3, 0.7). Wave k comes from its own source population with frequencies
p_k = p0 + s_k d at every locus (independent random signs s_k; star tree), with
d = sqrt(4 p0 q0 F/(2 - F)). At t = kT, fN residents chosen at random are removed
and replaced by fN immigrants with wealth wbar + 3 sd(w) and genotypes drawn from p_k
at all loci; immigrants have ancestry pi_k = 1 (all other pi_j = 0). Between
invasions the population evolves with newsims.step (V_n = 2).

Theory (Appendix E): per wave k, c_k = Cov(w, pi_k), m_k = mean(pi_k), V = Var(w).
  entry:            c_k = alpha sd f (1-f) (alpha = 3),  m_k = f
  each invasion:    c_j <- (1-f)(c_j - 3 sd f m_j),  m_j <- (1-f) m_j,  V <- (1-f)(1+9f) V
  each generation:  c_j <- lam c_j,  V <- lam V + (1-lam) V*
  locus level:      E[R^2] ~ sum_k [8F/(2-F)] c_k^2 / V  + drift term
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from newsims import step, mean_r2, lam, floor_r2 as _floor, Ne_of

def floor_r2(N, rho):
    return _floor(N, rho, Ne_of(N, 2))   # Vn = 2, Ne = N

OUT = os.environ.get("RESULTS_DIR", ".") + "/"


def run_invasions(N, rho, fst0, f, Tint, nwave, Tend, L, seed, log=None):
    """Simulate; return dict of per-generation arrays (composite R^2, Corr(w,pi_k), Cov, V, mean pi)."""
    rng = np.random.default_rng(seed)
    Vstar = f * (1 - f)   # as in the single-merger model; results are scale invariant
    sig = np.sqrt(Vstar * (1 - rho) / 2)
    w = rng.standard_normal(N) * np.sqrt(Vstar)
    p0 = rng.uniform(0.3, 0.7, L)
    d = np.sqrt(4 * p0 * (1 - p0) * fst0 / (2 - fst0))
    G = ((rng.random((N, L)) < p0).astype(np.int8) + (rng.random((N, L)) < p0)).astype(np.int8)
    pi = np.zeros((N, nwave))
    out = {k: np.full(Tend + 1, np.nan) for k in ("R2", "V")}
    out["corr"] = np.full((Tend + 1, nwave), np.nan)
    out["cov"] = np.full((Tend + 1, nwave), np.nan)
    out["mpi"] = np.full((Tend + 1, nwave), np.nan)
    out["fst_src"] = None
    for tt in range(Tend + 1):
        k = tt // Tint
        if tt % Tint == 0 and k < nwave:
            idx = rng.choice(N, int(f * N), replace=False)
            wnew = w.mean() + 3 * w.std()
            pk = p0 + rng.choice([-1.0, 1.0], L) * d
            if out["fst_src"] is None:   # exact Reynolds F_ST between source and ancestral residents
                pb = (p0 + pk) / 2
                out["fst_src"] = np.mean((pk - p0) ** 2) / np.mean(2 * pb * (1 - pb) + (pk - p0) ** 2 / 2)
            w[idx] = wnew
            n = len(idx)
            G[idx] = ((rng.random((n, L)) < pk).astype(np.int8)
                      + (rng.random((n, L)) < pk)).astype(np.int8)
            pi[idx] = 0.0
            pi[idx, k] = 1.0
        out["R2"][tt] = mean_r2(w, G)[0]
        out["V"][tt] = w.var()
        wc = w - w.mean()
        for j in range(min(k + 1, nwave)):
            out["cov"][tt, j] = wc @ (pi[:, j] - pi[:, j].mean()) / N
            out["mpi"][tt, j] = pi[:, j].mean()
            sp = pi[:, j].std()
            out["corr"][tt, j] = out["cov"][tt, j] / (w.std() * sp) if sp > 0 else np.nan
        if log is not None:
            log.write(f"{seed}\t{tt}\t{out['R2'][tt]:.6g}\t{out['V'][tt]:.5g}\t"
                      + "\t".join(f"{x:.5g}" for x in out["cov"][tt]) + "\n"); log.flush()
        if tt == Tend:
            break
        w, G, pi = step(w, G, pi, rho, sig, rng)
    return out


def predict(N, rho, fst0, f, Tint, nwave, Tend, Vstar=None):
    """Deterministic moment recursion (Appendix E). Returns composite E[R^2](t), per-wave terms, V(t)."""
    if Vstar is None:
        Vstar = f * (1 - f)
    L = lam(rho)
    c = np.zeros(nwave); m = np.zeros(nwave); V = Vstar
    terms = np.zeros((Tend + 1, nwave)); Vt = np.zeros(Tend + 1)
    Einf = floor_r2(N, rho)
    for tt in range(Tend + 1):
        k = tt // Tint
        if tt % Tint == 0 and k < nwave:
            sd = np.sqrt(V)
            for j in range(k):
                c[j] = (1 - f) * (c[j] - 3 * sd * f * m[j])
                m[j] = (1 - f) * m[j]
            c[k] = 3 * sd * f * (1 - f); m[k] = f
            V = (1 - f) * (1 + 9 * f) * V
        terms[tt] = 8 * fst0 / (2 - fst0) * c ** 2 / V
        Vt[tt] = V
        c = L * c; V = L * V + (1 - L) * Vstar
    drift = Einf - (Einf - 1 / N) * L ** (2 * np.arange(Tend + 1))
    return terms.sum(1) + drift, terms, Vt, drift


def cycle_average(rho, f, T, ncyc=40):
    """Steady-state cycle averages of the founder terms (drift omitted), in units of R0^2 (the
    newest-wave term at entry): returns (all waves, most recent wave only)."""
    _, terms, _, _ = predict(10**15, rho, 1e-9, f, T, ncyc, ncyc * T - 1)
    R0 = terms[(ncyc - 2) * T, ncyc - 2]
    seg = terms[(ncyc - 2) * T:(ncyc - 1) * T]
    return seg.sum(1).mean() / R0, seg[:, ncyc - 2].mean() / R0


if __name__ == "__main__":
    Tint, nwave, Tend, Ninv, rho, F, f, L = 30, 5, 160, 40000, 0.9, 0.02, 0.10, 300
    with open(OUT + "invasions_run.txt", "w") as log:
        log.write("seed\tt\tR2\tVarw\tcov_wave1..5\n")
        R = run_invasions(Ninv, rho, F, f, Tint, nwave, Tend, L, seed=9, log=log)
    pred, terms, _, drift = predict(Ninv, rho, F, f, Tint, nwave, Tend)
    ti = np.arange(Tend + 1)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2))
    wcols = plt.cm.viridis(np.linspace(0.85, 0.1, nwave))
    axL.semilogy(ti, np.sqrt(R["R2"]), color="k", lw=1.6, label="all loci (simulation)")
    axL.semilogy(ti, np.sqrt(pred), color="k", lw=1.0, ls="--", label="all loci (theory)")
    for k in range(nwave):
        seg = (ti >= k * Tint) & (ti < (k + 1) * Tint) if k < nwave - 1 else (ti >= k * Tint)
        axL.semilogy(ti[seg], np.sqrt(terms[seg, k]), color=wcols[k], lw=1.2,
                     label=f"wave {k+1} alone (theory)")
    axL.axhline(np.sqrt(floor_r2(Ninv, rho)), color="grey", lw=0.9, ls=":")
    axL.text(1, np.sqrt(floor_r2(Ninv, rho)) * 1.15, "mixing–drift equilibrium", fontsize=8, color="grey")
    axL.set_ylim(np.sqrt(floor_r2(Ninv, rho)) / 3, None)
    axL.set_xlabel("generations, $t$")
    axL.set_ylabel(r"RMS $\mathrm{Corr}(w, g_\ell)$")
    axL.set_title("Repeated colonization")
    axL.legend(frameon=False, fontsize=7.5, ncol=2)
    TT = np.arange(5, 101)
    for r, col in zip([0.5, 0.8, 0.9, 0.95], plt.cm.viridis([0.8, 0.55, 0.3, 0.05])):
        comp, newest = zip(*[cycle_average(r, f, T) for T in TT])
        axR.plot(TT, comp, color=col, lw=1.8, label=rf"$\rho={r:g}$, all waves")
        axR.plot(TT, newest, color=col, lw=1.0, ls="--")
    axR.plot([], [], color="grey", lw=1.0, ls="--", label="most recent wave only")
    axR.set_xlabel("generations between invasions, $T$")
    axR.set_ylabel(r"cycle-averaged $\mathrm{Corr}^2(w,g_\ell)\,/\,R_0^2$")
    axR.set_title("Cycle-averaged association under periodic colonization")
    axR.legend(frameon=False, fontsize=9)
    for ax in (axL, axR):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT + "fig_invasions.pdf"); plt.close(fig)
    print("fig_invasions done")
