"""Fig. selection caption: realized correlation of mates' wealth in generations 0-7 after a merger (colonist elite
f = 0.1 with w = 1, residents w = 0), rank matching (newsims.pair) vs stochastic rank matching (newsims.pair_noisy),
rho = 0.9, N = 10^4, wealth only (child wealth = midparent + N(0, f(1-f)(1-rho)/2), two children per pair).
Means over 5 replicates. Output: RESULTS_DIR/mate_corr_early.txt."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import newsims as ns
OUT = os.path.join(os.environ.get("RESULTS_DIR", "."), "mate_corr_early.txt")
N, rho, f = 10000, 0.9, 0.1
sig = np.sqrt(f * (1 - f) * (1 - rho) / 2)
with open(OUT, "w") as fo:
    fo.write("# rule  Corr(mates' wealth) at generations 0..7 after the merger, mean over 5 replicates\n")
    for name, fn in (("rank", ns.pair), ("noisy", ns.pair_noisy)):
        out = []
        for rep in range(5):
            rng = np.random.default_rng(rep)
            w = np.zeros(N); w[rng.choice(N, int(f * N), replace=False)] = 1.0
            cs = []
            for g in range(8):
                a, b = fn(w, rho, rng)
                cs.append(np.corrcoef(w[a], w[b])[0, 1])
                m = (w[a] + w[b]) / 2
                w = np.concatenate([m, m]) + rng.normal(0, sig, N)
            out.append(cs)
        fo.write(name + " " + " ".join(f"{x:.3f}" for x in np.mean(out, 0)) + "\n")
