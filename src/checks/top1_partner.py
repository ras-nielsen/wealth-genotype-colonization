"""App. D: probability that the partner of an individual in the top 1% of wealth is also in the top 1%,
rank matching (newsims.pair) vs stochastic rank matching (newsims.pair_noisy), rho = 0.9, N = 10^4,
Gaussian wealth (pairing depends only on ranks). Output: RESULTS_DIR/top1_partner.txt."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import newsims as ns
OUT = os.path.join(os.environ.get("RESULTS_DIR", "."), "top1_partner.txt")
rho = 0.9
with open(OUT, "w") as fo:
    fo.write("# N rule P(partner in top 1% | self in top 1%), rho = 0.9, pairings pooled over 400000/N draws, seed 1\n")
    for N in (10000,):
        rng = np.random.default_rng(1)
        for name, f in (("rank", ns.pair), ("noisy", ns.pair_noisy)):
            hits = tot = 0
            for r in range(max(1, 400000 // N)):
                w = rng.standard_normal(N)
                a, b = f(w, rho, rng)
                thr = np.quantile(w, 0.99)
                ta = w[a] >= thr; tb = w[b] >= thr
                hits += np.sum(ta & tb) * 2; tot += np.sum(ta) + np.sum(tb)
            fo.write(f"{N} {name} {hits / tot:.4f}\n"); fo.flush()
