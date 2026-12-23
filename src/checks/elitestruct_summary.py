"""Table tab:elitestruct from elite_equilibrium_traj.txt and elite_equilibrium_clan.txt, generations 1,000-4,000
(all records of all replicates pooled): NR2_ped mean and means over 1,000-2,499 / 2,500-4,000; N_e = harmonic mean of
Ne_ped; predicted N_e = N/(1 + Q^2 s^2), Q = 2/(1-rho); leading eigenvector share1 and c1 (sample of 2,000); top-10
ancestors 100 generations back: genome share (%), mean standardized wealth, correlation of share with wealth.
Output: RESULTS_DIR/checks/elitestruct_summary.txt
"""
import os
import re
from collections import defaultdict
import numpy as np

D = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
ORDER = [(0.95, 0.0, "mixture"), (0.95, 0.02, "mixture"), (0.95, 0.05, "mixture"), (0.95, 0.1, "mixture"),
         (0.95, 0.05, "noisy"), (0.8, 0.1, "mixture")]


def key(p):
    return float(p[1][4:]), float(p[2][2:]), p[3]


T = defaultdict(list); hdr = None
for line in open(os.path.join(D, "elite_equilibrium_traj.txt")):
    if line.startswith("#"):
        continue
    if line.startswith("N rho"):
        hdr = line.split(); continue
    p = line.split()
    T[key(p)].append({k: float(v) for k, v in zip(hdr[5:], p[5:])} | {"rep": int(p[4][4:])})

C = defaultdict(list)
pat = re.compile(r"D=100 Neff_anc=\S+ top1=\S+ top10=(\S+) corr_top10share_w=(\S+) wz_top10anc=(\S+)")
for line in open(os.path.join(D, "elite_equilibrium_clan.txt")):
    if line.startswith("#"):
        continue
    p = line.split()
    m = pat.search(line)
    if m and 1000 <= int(p[5]) <= 4000:
        C[key(p)].append(tuple(map(float, m.groups())))

out = ["# Table tab:elitestruct: rho | s | pairing | NR2 mean | halves | N_e simulated | N_e predicted | share | corr. | "
       "top-10 genome (%) | wealth (SD) | corr. | reps"]
for k in ORDER:
    rows = T[k]
    def m(col, a, b, harm=False):
        x = np.array([r[col] for r in rows if a <= r["gen"] <= b and np.isfinite(r[col])])
        return len(x) / np.sum(1 / x) if harm else x.mean()
    rho, s, pr = k
    pred = 1e4 / (1 + (2 / (1 - rho)) ** 2 * s * s)
    cl = np.array(C[k])
    out.append(f"{rho} | {s} | {pr} | {m('NR2_ped', 1000, 4000):.1f} | {m('NR2_ped', 1000, 2499):.1f} / "
               f"{m('NR2_ped', 2500, 4000):.1f} | {m('Ne_ped', 1000, 4000, True):.0f} | {'--' if s == 0 else f'{pred:.0f}'} | "
               f"{m('share1', 1000, 4000):.3f} | {m('c1', 1000, 4000):.3f} | {100 * cl[:, 0].mean():.1f} | "
               f"{cl[:, 2].mean():.2f} | {cl[:, 1].mean():.3f} | {len({r['rep'] for r in rows})}")

with open(os.path.join(D, "elitestruct_summary.txt"), "w") as fo:
    fo.write("\n".join(out) + "\n")
print("\n".join(out))
