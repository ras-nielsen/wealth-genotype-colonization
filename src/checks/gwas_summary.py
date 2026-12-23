"""Table tab:gwaseq and the App. H numbers on single-marker tests, from gwas_equilibrium.txt (10,000 further
markers) and gwas_equilibrium_lg.txt (50,000 further markers). Cells: mean chi^2 over tested markers (mean over
replicates) and, in parentheses, the mean number of markers with p < 5e-8.
Output: RESULTS_DIR/checks/gwas_summary.txt
"""
import os
import numpy as np

D = os.path.join(os.environ.get("RESULTS_DIR", "."), "checks")


def load(fn):
    rows, hdr = [], None
    for line in open(os.path.join(D, fn)):
        if line.startswith("#"):
            continue
        p = line.split()
        if hdr is None:
            hdr = p; continue
        rows.append(dict(zip(hdr, p)))
    return rows


A, B = load("gwas_equilibrium.txt"), load("gwas_equilibrium_lg.txt")


def sel(rows, model="eq", y="real", **k):
    return [r for r in rows if r["model"] == model and r["y"] == y and all(float(r[a]) == v for a, v in k.items())]


def cell(rows, method, **k):
    x = [r for r in sel(rows, **k) if r["method"] == method]
    if not x:
        return "--"
    return f"{np.mean([float(r['meanchi2']) for r in x]):.2f} ({np.mean([float(r['obs8']) for r in x]):.1f})"


out = ["# Table tab:gwaseq: rho | n | Eq. chifloor | uncorrected | PCs | LMM, L_G = 1e4 | LMM, L_G = 5e4 | LMM, all markers",
       "# (uncorrected, PCs, LMM L_G = 1e4 and LMM all markers from the runs with 10,000 further markers; reps = replicates)"]
for rho in (0.5, 0.8, 0.95):
    for n in (10000, 1000):
        k = dict(rho=rho, n=n)
        th = 1 + float(sel(A, **k)[0]["th_N"])
        reps = len({r["rep"] for r in sel(A, **k)})
        out.append(f"{rho} | {n} | {th:.2f} | {cell(A, 'raw', **k)} | {cell(A, 'PC10_all', **k)} | {cell(A, 'LMM_ho', **k)} | "
                   f"{cell(B, 'LMM_ho', **k)} | {cell(A, 'LMM_all', **k)}   reps={reps}")

out.append("\n# wealth-permuted controls (all eq rows, both sets of runs): range of mean chi^2 per method; markers with p < 5e-8")
for m in ("raw", "PC10_all", "LMM_all", "LMM_ho"):
    x = [r for r in sel(A, y="perm") + sel(B, y="perm") if r["method"] == m]
    out.append(f"{m}: mean chi^2 {min(float(r['meanchi2']) for r in x):.3f}-{max(float(r['meanchi2']) for r in x):.3f}; "
               f"p < 5e-8: {sum(int(r['obs8']) for r in x)} (expected {sum(float(r['exp8']) for r in x):.2f})")

out.append("\n# rho = 0.95, n = 1,000: markers with p < 5e-8 per replicate, both sets of runs")
for m in ("raw", "PC10_all", "LMM_all", "LMM_ho"):
    v = [int(r["obs8"]) for r in sel(A, rho=0.95, n=1000) + sel(B, rho=0.95, n=1000) if r["method"] == m]
    out.append(f"{m}: mean {np.mean(v):.1f}, max {max(v)}, values {v}")

out.append("\n# genomic control (50,000 further markers): markers with genomic-control-corrected p < 5e-8, sum over "
           "replicates, per rho, n and method (expected per replicate 0.001)")
for rho in (0.8, 0.95):
    for n in (10000, 1000):
        out.append(f"rho={rho} n={n}: " + ", ".join(
            f"{m} {sum(int(r['gc8']) for r in sel(B, rho=rho, n=n) if r['method'] == m)}" for m in ("raw", "PC10_all", "LMM_all", "LMM_ho")))

out.append("\n# repeated colonization (model inv, n = N = 1e4): mean chi^2 and markers with p < 5e-8 per replicate")
for m in ("raw", "PC10_all"):
    x = [r for r in sel(A, model="inv", n=10000) if r["method"] == m]
    out.append(f"{m}: mean chi^2 {np.mean([float(r['meanchi2']) for r in x]):.2f}; p < 5e-8: {[int(r['obs8']) for r in x]}")

with open(os.path.join(D, "gwas_summary.txt"), "w") as fo:
    fo.write("\n".join(out) + "\n")
print("\n".join(out))
