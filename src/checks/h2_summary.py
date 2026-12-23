"""Table tab:hepc and App. H: means over replicates of h2_equilibrium.txt per (N, rho, n, set, LG).
Columns as in h2_equilibrium.txt; th_HE = Eq. hepedigree with N_e = N and the L used; den/th_den = observed mean
squared off-diagonal GRM entry relative to 1/L + 2/(3N); HE0_sd, REML0_sd = SD over replicates.
Output: RESULTS_DIR/checks/h2_summary.txt
"""
import os
import numpy as np
from collections import defaultdict

RES = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
rows = []
with open(os.path.join(RES, "h2_equilibrium.txt")) as f:
    hdr = None
    for line in f:
        if line.startswith("#"):
            continue
        p = line.split()
        if hdr is None:
            hdr = p; continue
        rows.append(dict(zip(hdr, p)))

KEY = ["N", "rho", "n", "set", "LG"]
OUTC = ["n_used", "L", "th_HE", "HE0", "HE10", "REML0", "REML10", "num", "th_num", "den", "th_den"]
groups = defaultdict(list)
for r in rows:
    groups[tuple(r[k] for k in KEY)].append({c: float(r[c]) for c in OUTC})

with open(os.path.join(RES, "h2_summary.txt"), "w") as fo:
    fo.write("# h2_summary: means over replicates of h2_equilibrium.txt (reps = number of replicates); "
             "den/th_den = ratio of means.\n")
    fo.write(" ".join(KEY + ["reps"] + OUTC + ["den/th_den", "HE0_sd", "REML0_sd"]) + "\n")
    for k in sorted(groups, key=lambda k: (int(k[0]), float(k[1]), -int(k[2]), k[3], int(k[4]))):
        g = groups[k]
        m = {c: np.mean([d[c] for d in g]) for c in OUTC}
        fo.write(" ".join(k) + f" {len(g)} " + " ".join(f"{m[c]:.4g}" for c in OUTC)
                 + f" {m['den'] / m['th_den']:.3f} {np.std([d['HE0'] for d in g]):.3g} {np.std([d['REML0'] for d in g]):.3g}\n")
print("wrote", os.path.join(RES, "h2_summary.txt"))
