"""Check the repeated-colonization theory (newsims2_inv.predict) against simulation, several seeds.
Writes invasions_check.txt: per seed and per generation, simulated composite R^2, and per-wave Cov(w, pi_k);
then a summary comparing simulated and predicted values."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from newsims2_inv import run_invasions, predict
from newsims import lam

Tint, nwave, Tend, N, rho, F, f, L = 30, 5, 160, 40000, 0.9, 0.02, 0.10, 300
seeds = [101, 102, 103, 104]
here = os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__)))
runs = []
with open(os.path.join(here, "invasions_check_raw.txt"), "w") as log:
    log.write("seed\tt\tR2\tVarw\tcov_wave1..5\n")
    for s in seeds:
        runs.append(run_invasions(N, rho, F, f, Tint, nwave, Tend, L, s, log=log))
pred, terms, Vt, drift = predict(N, rho, F, f, Tint, nwave, Tend)
Lm = lam(rho)
R2 = np.array([r["R2"] for r in runs]); cov = np.array([r["cov"] for r in runs]); V = np.array([r["V"] for r in runs])
# predicted covariances from the recursion
c = np.zeros(nwave); m = np.zeros(nwave); Vp = f * (1 - f); cpred = np.full((Tend + 1, nwave), np.nan)
for tt in range(Tend + 1):
    k = tt // Tint
    if tt % Tint == 0 and k < nwave:
        sd = np.sqrt(Vp)
        for j in range(k):
            c[j] = (1 - f) * (c[j] - 3 * sd * f * m[j]); m[j] = (1 - f) * m[j]
        c[k] = 3 * sd * f * (1 - f); m[k] = f; Vp = (1 - f) * (1 + 9 * f) * Vp
    cpred[tt, :k + 1 if k < nwave else nwave] = c[:k + 1 if k < nwave else nwave]
    c = Lm * c; Vp = Lm * Vp + (1 - Lm) * f * (1 - f)
with open(os.path.join(here, "invasions_check.txt"), "w") as fo:
    fo.write(f"N={N} rho={rho} F={F} f={f} T={Tint} waves={nwave} L={L} seeds={seeds}\n")
    fo.write("exact Reynolds F_ST source vs ancestral residents (seed 1): %.5f\n" % runs[0]["fst_src"])
    fo.write("\nComposite mean R^2 over loci: simulated (mean +- se over seeds) vs predicted\n")
    fo.write("t\tsim\tse\tpred\tratio\n")
    for tt in [0, 1, 5, 10, 20, 29, 30, 31, 40, 59, 60, 61, 90, 120, 121, 140, 160]:
        mu, se = R2[:, tt].mean(), R2[:, tt].std(ddof=1) / np.sqrt(len(seeds))
        fo.write(f"{tt}\t{mu:.5g}\t{se:.2g}\t{pred[tt]:.5g}\t{mu/pred[tt]:.3f}\n")
    fo.write("\nCov(w, pi_k): simulated mean vs predicted, just before / just after each invasion\n")
    fo.write("t\twave\tsim\tpred\n")
    for tt in [29, 30, 59, 60, 89, 90, 119, 120, 160]:
        for j in range(nwave):
            if not np.isnan(cpred[tt, j]):
                fo.write(f"{tt}\t{j+1}\t{cov[:, tt, j].mean():.5g}\t{cpred[tt, j]:.5g}\n")
    fo.write("\nVar(w): sim vs pred at t = 0, 30, 31, 45, 59\n")
    for tt in [0, 30, 31, 45, 59]:
        fo.write(f"{tt}\t{V[:, tt].mean():.5g}\t{Vt[tt]:.5g}\n")
    fo.write("\nCycle-average composite R^2 over t = 120..149 (excluding t = 150 wave?): sim %.5g pred %.5g\n"
             % (R2[:, 120:150].mean(), pred[120:150].mean()))
print("done")
