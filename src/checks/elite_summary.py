"""Table tab:elitegwas and the App. H switch-off numbers, from elite_equilibrium_{gwas,h2}.txt and
elite_switch_{traj,gwas,h2}.txt. Means over replicates.
Output: RESULTS_DIR/checks/elite_summary.txt
"""
import os
import numpy as np
import pandas as pd

D = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")
out = []


def P(s=""):
    out.append(s); print(s)


def read_tab(fn):
    hdr = None; rows = []
    for line in open(os.path.join(D, fn)):
        if line.startswith("#"):
            continue
        if line.startswith("N rho"):
            hdr = line.split(); continue
        rows.append([v.split("=")[-1] for v in line.split()])
    df = pd.DataFrame(rows, columns=hdr)
    for c in df.columns:
        if c not in ("pairing", "method"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


ORDER = [(0.95, 0.0, "mixture"), (0.95, 0.02, "mixture"), (0.95, 0.05, "mixture"), (0.95, 0.1, "mixture"),
         (0.95, 0.05, "noisy"), (0.8, 0.1, "mixture")]
G = read_tab("elite_equilibrium_gwas.txt"); H = read_tab("elite_equilibrium_h2.txt")
P("# Table tab:elitegwas (generation 4,000, n = N = 1e4): rho | s | pairing | uncorrected mean chi^2 | genomic-control "
  "factor / mean chi^2 | PCs | LMM, further markers | LMM, all markers | HE | HE + PCs | reps")
for rho, s, pr in ORDER:
    g = G[(G.rho == rho) & (G.s == s) & (G.pairing == pr) & (G.TE == 4000) & (G.n == 10000)]
    h = H[(H.rho == rho) & (H.s == s) & (H.pairing == pr) & (H.TE == 4000) & (H.n == 10000)]
    mc = {m: g[g.method == m].meanchi2.mean() for m in ("raw", "PC10_all", "LMM_ho", "LMM_all")}
    raw = g[g.method == "raw"]
    P(f"{rho} | {s} | {pr} | {mc['raw']:.1f} | {(raw.lamGC / raw.meanchi2).mean():.2f} | {mc['PC10_all']:.2f} | "
      f"{mc['LMM_ho']:.2f} | {mc['LMM_all']:.2f} | {h.HE0.mean():.1f} | {h.HE10.mean():.2f} | {raw.rep.nunique()}")

T = read_tab("elite_switch_traj.txt")
P("\n# Switch-off (elite_switch.py): pedigree N E[R^2] (NR2_ped) by d = generations since s was set to 0, mean over "
  "replicates; reference = runs with s = 0 throughout (mean over d >= 0). Fitted per-generation factor of the excess "
  "over the reference (least-squares line of log excess on d, d = 0..20); theory lambda^2.")
ds = [-50, -20, -10, 0, 1, 2, 4, 8, 12, 16, 20]
for rho, g in T.groupby("rho"):
    ref = g[(g.s == 0) & (g.gen >= 0)].NR2_ped.mean()
    lam2 = ((1 + rho) / 2) ** 2
    P(f"rho={rho}: reference {ref:.2f}; lambda^2 = {lam2:.3f}")
    P("  d:        " + " ".join(f"{d:>6d}" for d in ds))
    for s, h in g[g.s > 0].groupby("s"):
        mm = h.groupby("gen").NR2_ped.mean()
        P(f"  s={s:<5} " + " ".join(f"{mm.get(d, np.nan):6.1f}" for d in ds))
        dd = np.arange(0, 21); ex = np.array([mm.get(d, np.nan) - ref for d in dd]); ok = ex > 0
        b = np.polyfit(dd[ok], np.log(ex[ok]), 1)
        P(f"  s={s}: fitted factor per generation {np.exp(b[0]):.3f}")

X = read_tab("elite_switch_gwas.txt")
P("\n# Switch-off single-marker tests: mean chi^2 and markers with p < 5e-8 (sum over replicates) by d, "
  "methods raw / PC10_all / LMM_all / LMM_ho")
for (rho, s, n), g in X.groupby(["rho", "s", "n"]):
    cells = []
    for d, gd in g.groupby("TE"):
        cells.append(f"d={int(d)}: " + " ".join(
            f"{gd[gd.method == m].meanchi2.mean():.2f}[{int(gd[gd.method == m].obs8.sum())}]"
            for m in ("raw", "PC10_all", "LMM_all", "LMM_ho")))
    P(f"rho={rho} s={s} n={int(n)} | " + " | ".join(cells))

Y = read_tab("elite_switch_h2.txt")
P("\n# Switch-off Haseman-Elston estimate (HE0, GRM of the further markers) by d")
for (rho, s, n), g in Y.groupby(["rho", "s", "n"]):
    P(f"rho={rho} s={s} n={int(n)} | " + " | ".join(f"d={int(d)}: {gd.HE0.mean():.2f}" for d, gd in g.groupby("TE")))

with open(os.path.join(D, "elite_summary.txt"), "w") as fo:
    fo.write("\n".join(out) + "\n")
