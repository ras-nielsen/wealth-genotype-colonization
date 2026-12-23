"""Closed-form numbers quoted in the paper, each written with its formula to paper_numbers.txt.

Notation: rho = spousal wealth correlation, lambda = (1 + rho)/2, F = F_ST,0, N = population size,
Ne = effective size (Ne = N for V_n = 2), n = GWAS sample size, L = number of markers,
R_t = Corr(w, g_l) at one marker in generation t. Simulation-based numbers come from the other scripts.
"""
import os
import numpy as np
from scipy.stats import chi2
from newsims import lam, floor_r2
from newsims2_inv import predict, cycle_average

OUT = os.environ.get("RESULTS_DIR", ".") + "/"
lines = []


def out(section, label, value, formula=""):
    s = f"[{section}] {label}: {value}" + (f"    <- {formula}" if formula else "")
    lines.append(s)
    print(s)


def head(title):
    lines.append("")
    lines.append("== " + title)
    print("\n== " + title)


def corr_wg(rho, F, t):
    """Eq. (Rt), equal merger, Mendelian transmission."""
    L = lam(rho)
    if t == 0:
        return np.sqrt(F)
    return np.sqrt(2 * F) * L ** t / np.sqrt((2 - F) + rho * F * L ** (2 * t - 2))


def Rinf(N, rho, Ne=None):
    return np.sqrt(floor_r2(N, rho, N if Ne is None else Ne))


def tstar_simple(R0sq, N, rho):
    """T* = ln(R_0^2 / E[R^2]_inf) / (2 ln(1/lambda)) (Section 2.5)."""
    return np.log(R0sq / floor_r2(N, rho, N)) / (2 * np.log(1 / lam(rho)))


def tstar_relax(N, rho, F, f, Tend=400):
    """T* with the wealth-variance relaxation (App. E): first time the newest-wave term of the moment
    recursion (newsims2_inv.predict, single wave) falls to the mixing-drift equilibrium (log-linear interpolation)."""
    _, terms, _, _ = predict(N, rho, F, f, Tend + 1, 1, Tend)
    y = np.log(terms[:, 0]); e = np.log(floor_r2(N, rho, N))
    i = np.argmax(y < e)
    return (i - 1) + (y[i - 1] - e) / (y[i - 1] - y[i])


def renewal(rho, T):
    """Eq. (renewal) founder part, in units of R_0^2: (1 - lambda^2T)/(T (1 - lambda^2))."""
    L2 = lam(rho) ** 2
    return (1 - L2 ** T) / (T * (1 - L2))


cgw = chi2.isf(5e-8, 1)

# ---------------------------------------------------------------- Section 2.2
head("Sec. 2.2  Decay under random mating; mixing-drift equilibrium")
out("2.2", "R_0 = sqrt(F) for F = 0.01", f"{np.sqrt(0.01):.3f}")
out("2.2", "rho = 0: fraction of R_0 left after 7 generations", f"{0.5**7:.4f}", "lambda^7, lambda = 1/2")
out("2.2", "rho = 0: R_inf for N = Ne = 1e4", f"{Rinf(1e4, 0):.4f}", "sqrt(5/(3N))")

# ---------------------------------------------------------------- Section 2.3
head("Sec. 2.3  Assortative mating")
for r in (0, 0.5, 0.8, 0.9, 0.95, 0.99):
    out("2.3", f"half-life t_1/2 at rho = {r}", f"{np.log(2) / np.log(2 / (1 + r)):.1f} generations",
        "ln 2 / ln(2/(1+rho))")


def Rfull_rel(r, tt, N=1e4, F=0.01):
    """RMS R_t / R_0 in a population of N = Ne (Fig. am, left)."""
    l2 = lam(r) ** (2 * tt); E = Rinf(N, r) ** 2
    return np.sqrt(F * l2 + E * (1 - l2)) / np.sqrt(F)


for r in (0.5, 0.8):
    out("2.3", f"N = 1e4, F = 0.01, rho = {r}: R_10 / R_0", f"{Rfull_rel(r, 10):.2f}",
        "sqrt(F lambda^2t + E[R^2]_inf (1 - lambda^2t)) / sqrt(F)")
tt = np.arange(0, 500, 0.01)
for r in (0.9, 0.95):
    out("2.3", f"N = 1e4, F = 0.01, rho = {r}: generations with R_t > R_0 / 2",
        f"{tt[np.argmax(Rfull_rel(r, tt) <= 0.5)]:.0f}")
out("2.3", "N = 1e4, F = 0.01, rho = 0.99: R_inf / R_0", f"{Rinf(1e4, 0.99) / 0.1:.2f}")
out("2.3", "rho = 0.95, N = Ne = 1e4: R_inf", f"{Rinf(1e4, 0.95):.4f}", "sqrt(1/N + lambda/(Ne(1-lambda^2)))")
out("2.3", "threshold sqrt(2) - 1", f"{np.sqrt(2) - 1:.3f}")
for r in (0.8, 0.9, 0.95):
    out("2.3", f"r*^2 at rho = {r}", f"{(r**2 + 2*r - 1) / (2*r):.3f}", "(rho^2 + 2 rho - 1)/(2 rho)")
for r in (0.4, 0.8):
    out("Disc", f"rho = {r}: half-life", f"{np.log(2) / np.log(1 / lam(r)):.2f} generations", "ln 2 / ln(1/lambda)")

# ---------------------------------------------------------------- Section 2.5, App. E
head("Sec. 2.5 / App. E  Repeated colonization (elite f = 0.1, alpha = 3 SD, rho = 0.9, F = 0.02, N = 4e4)")
f, a = 0.1, 3
R0e = 4 * a**2 * f**2 * (1 - f) / (1 + a**2 * f)
out("E", "R_0^2 / F", f"{R0e:.3f}", "4 alpha^2 f^2 (1-f)/(1 + alpha^2 f)")
out("2.5/E", "T* from the expression", f"{tstar_simple(R0e * 0.02, 4e4, 0.9):.1f} generations",
    "ln(R_0^2/E[R^2]_inf)/(2 ln(1/lambda))")
out("2.5/E", "T* with the wealth-variance relaxation", f"{tstar_relax(4e4, 0.9, 0.02, f):.1f} generations",
    "newsims2_inv.predict, single wave, newest term = equilibrium")
for r in (0.8, 0.9, 0.95):
    for T in (5, 10, 15):
        allw, newest = cycle_average(r, f, T)
        out("2.5/E", f"cycle average / R_0^2, infinite population, rho = {r}, T = {T}",
            f"all waves {allw:.2f}; newest only {newest:.2f}; Eq. renewal {renewal(r, T):.2f}; "
            f"newest/renewal {newest / renewal(r, T):.2f}; all/renewal {allw / renewal(r, T):.2f}; "
            f"all/newest {allw / newest:.2f}", "newsims2_inv.cycle_average")
e = floor_r2(4e4, 0.9, 4e4) / (R0e * 0.02)
for T in (10, 15):
    allw, _ = cycle_average(0.9, f, T)
    out("2.5", f"cycle average / R_0^2 incl. equilibrium, N = 4e4, T = {T}", f"{allw * (1 - e) + e:.2f}",
        "A_inf (1 - E_inf/R_0^2) + E_inf/R_0^2, as in Eq. renewal")

# ---------------------------------------------------------------- SNP heritability, App. B
head("Sec. 2.8 / App. B  SNP heritability after a merger (F = 0.01)")
F = 0.01
for r in (0.8, 0.95):
    K = r / (2 * (r**2 + 2*r - 1))
    for L in (1e4, 1e5, 1e6):
        s2 = (2 - F) / (8 * L * F)
        tc = np.log(K / s2) / (2 * np.log(1 / lam(r)))
        out("B", f"rho = {r}, L = {L:.0e}: crossover t_c", f"{tc:.0f} generations",
            "ln(K/sigma_e^2)/(2 ln(1/lambda)), K = rho/(2(rho^2+2rho-1)), sigma_e^2 = (2-F)/(8LF)")
out("B", "rho = 0.95: 1/(1 - lambda^2)", f"{1 / (1 - lam(0.95)**2):.1f} generations")
x = np.linspace(0.3, 0.7, 400001); pq = x * (1 - x)
out("B", "weights delta instead of nu: factor on V_e, pbar ~ U(0.3, 0.7)", f"{np.mean(pq**2) / np.mean(pq)**2:.4f}",
    "mean((pq)^2) / mean(pq)^2")

# ---------------------------------------------------------------- chi-square, PCA
head("Sec. 2.8 / 2.9 / App. H  GWAS chi-square and PCA detection")
n = 5e5
out("H", "chi^2_gw (1 d.f., p = 5e-8)", f"{cgw:.1f}")
R = corr_wg(0.95, 0.01, 40)
out("2.8", "rho = 0.95, F = 0.01, n = 5e5: E[chi^2] at t = 40", f"{1 + n * R**2 / (1 - R**2):.0f}",
    "1 + n R_t^2/(1 - R_t^2); compare 10 x chi^2_gw = %.0f" % (10 * cgw))
out("H", "L > n/chi^2_gw^2 threshold factor (chi^2_gw = 30)", f"{30**2}")
out("2.9/H", "PCA margin chi^2_gw sqrt(L/n), L = 6e4, n = 5e5", f"{cgw * np.sqrt(6e4 / n):.1f}-fold")
v = 30 * 1e6 / 5e5
out("H", "V_pi/V_e needed for hits, chi^2_gw = 30, L = 1e6, n = 5e5, r_t = 1", f"{v:.0f}", "chi^2_gw L/(n r_t^2)")
out("H", "omega at that V_pi/V_e; remaining fraction (1-omega)^2/(1-omega)", f"{v / (v + 1):.3f}; {1 / (v + 1):.3f}",
    "omega = V_pi/(V_pi + V_e)")

# ---------------------------------------------------------------- mixing-drift equilibrium, App. C
head("App. C / H  Mixing-drift equilibrium (N = Ne)")
for r in (0.0, 0.5, 0.8, 0.9, 0.95):
    out("C", f"rho = {r}: N E[R^2]_inf", f"{1 + lam(r) / (1 - lam(r)**2):.2f}", "1 + lambda/(1-lambda^2), Eq. floor")
for r in (0.5, 0.8, 0.95):
    l = lam(r)
    out("H", f"rho = {r}: E[h2_HE], Ne = 1e4, L = 5000", f"{(l/(1-l*l))/(1e4/5000 + 2/3):.2f}",
        "[lambda/(1-lambda^2)]/(Ne/L + 2/3)")
    for nn in (1e4, 1e3):
        out("H", f"rho = {r}: E[chi^2], N = Ne = 1e4, n = {nn:.0e}", f"{1 + nn*l/(1e4*(1-l*l)):.2f}",
            "1 + n lambda/(Ne(1-lambda^2)), Eq. chifloor")
for k in (6, 8):
    kap = 1 - k / 2000
    out("C", f"lambda~ = (1 + rho kappa)/2 at rho = 0.9, N = 2000, N(1-kappa) = {k}", f"{(1 + 0.9 * kap) / 2:.4f}")
for r in (0.9, 0.95):
    l = lam(r); F0 = 1 + l / (1 - l * l)
    for N in (2000, 1e4):
        v = []
        for k in (6, 8):
            b = (1 + r * (1 - k / N)) / 2
            v += [1 + l / (1 - b * b), ((1 - l * l) + l) / (1 - b * b)]
        out("C", f"rho = {r}, N = {N:.0f}: corrected N E[R^2]_inf, N(1-kappa) = 6-8",
            f"{min(v):.2f}-{max(v):.2f} (lowered {100 * (1 - max(v) / F0):.2f}-{100 * (1 - min(v) / F0):.2f}%)",
            "1 + lambda/(1-b^2) or [(1-lambda^2) + lambda]/(1-b^2), b = (1 + rho kappa)/2")

# ---------------------------------------------------------------- biobank
head("Sec. 2.9 / Discussion / App. H  Biobank sample (n = 4.5e5, off-diagonal GRM variance 2e-5)")
nb, vA = 4.5e5, 2e-5
for Ne in (8e6, 2.7e7, 1e6):
    ex, he = [], []
    for l in (0.70, 0.79):
        Q = l / (Ne * (1 - l**2))
        ex.append(nb * Q); he.append(Q / (vA + 2 / (3 * Ne)))
    out("H", f"lambda = 0.70 / 0.79, Ne = {Ne:.1e}: excess mean chi^2; HE", f"{ex[0]:.3f} / {ex[1]:.3f}; {he[0]:.4f} / {he[1]:.4f}",
        "n lambda/(Ne(1-lambda^2)); [lambda/(Ne(1-lambda^2))]/(vA + 2/(3Ne))")
out("H", "PCA detection threshold sqrt(n/L), L = 6e4", f"{np.sqrt(nb / 6e4):.2f}")
for k in (4, 8):
    out("H", f"lambda = 0.70 / 0.79: fraction of excess left after {k} generations", f"{0.7**(2*k):.4f} / {0.79**(2*k):.4f}",
        "lambda^(2k)")

# ---------------------------------------------------------------- Discussion
head("Discussion  Norman conquest, the Americas, caste-like endogamy")
out("Disc", "Norman: sqrt(F) 0.93^28, F = 0.01", f"{0.1 * 0.93**28:.4f}")
v = [corr_wg(r, Fx, t) for r in (0.8, 0.9) for Fx in (0.11, 0.14) for t in (12, 20)]
out("Disc", "Americas: R_t for rho = 0.8-0.9, F = 0.11-0.14, t = 12-20", f"{min(v):.3f}-{max(v):.3f}", "Eq. (Rt)")
out("Disc", "rho = 0.99: half-life", f"{np.log(2) / np.log(2 / 1.99):.0f} generations")

# ---------------------------------------------------------------- other appendices
head("Appendices F, G")
out("F", "X:autosome association ratio, male / female elite", f"{2/3:.3f} / {4/3:.3f}")
for nloc in (10, 100):
    out("G", f"genomic fraction of {nloc} loci x 1e5 bp in 3.1 Gb", f"{nloc * 1e5 / 3.1e9:.1e}")

with open(OUT + "paper_numbers.txt", "w") as fo:
    fo.write(__doc__.strip() + "\n" + "\n".join(lines) + "\n")
