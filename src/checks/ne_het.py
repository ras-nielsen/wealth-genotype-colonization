"""N_e from the decay of heterozygosity at s = 0 for pair offspring-number variance
V_n = 2 (multinomial), 4, 6 (Dirichlet-multinomial; offspring_counts in newsims.py), against
Wright's N_e = 4N/(2 + V_n). Engine newsims.step, N = 2000, rho = 0 (random pairing)
and rho = 0.9, L = 1000 neutral loci, p0 ~ U(0.3, 0.7), T = 2000 generations, 10 seeds per
(rho, V_n).
Estimates: (i) least-squares fit through the origin of log(H_t/H_0) = t log(1 - 1/(2N_e)),
H_t = mean over loci of 2p(1-p); (ii) N_e = sum p(1-p) / (2 sum (Delta p)^2) over loci and
generations. Output: ne_het.txt.  Run: python run_all.py --only ne_het (or from src/: python checks/ne_het.py)
"""
import sys, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from newsims import step, Ne_of

N, L, T = 2000, 1000, 2000
OUT = os.path.join(os.environ.get("RESULTS_DIR", os.path.dirname(os.path.abspath(__file__))), "ne_het.txt")


def run(args):
    rho, Vn, seed = args
    rng = np.random.default_rng(seed)
    p0 = rng.uniform(0.3, 0.7, L)
    G = ((rng.random((N, L)) < p0).astype(np.int8) + (rng.random((N, L)) < p0)).astype(np.int8)
    w = 0.5 * rng.standard_normal(N)
    sig = np.sqrt(0.25 * (1 - rho) / 2)
    p = G.mean(0) / 2
    H = [(2 * p * (1 - p)).mean()]; num = den = 0.0
    for t in range(T):
        w, G, _ = step(w, G, None, rho, sig, rng, Vn=Vn)
        pn = G.mean(0) / 2
        num += (p * (1 - p)).sum(); den += ((pn - p) ** 2).sum()
        p = pn
        H.append((2 * p * (1 - p)).mean())
    H = np.array(H); t = np.arange(T + 1)
    y = np.log(H / H[0]); b = (t * y).sum() / (t * t).sum()
    return rho, Vn, seed, 1 / (2 * (1 - np.exp(b))), num / (2 * den)


if __name__ == "__main__":
    jobs = [(rho, Vn, 900 + k) for rho in (0.0, 0.9) for Vn in (2, 4, 6) for k in range(10)]
    res = []
    with open(OUT, "w") as fo, Pool(int(os.environ.get("N_CORES", min(8, os.cpu_count())))) as pool:
        for r in pool.imap_unordered(run, jobs):
            res.append(r)
            fo.write("rho=%g Vn=%g seed=%d Ne_het=%.1f Ne_dp=%.1f\n" % r); fo.flush()
        fo.write("\nrho Vn  Wright 4N/(2+Vn)  Ne_het (mean +- se)  ratio   Ne_dp (mean +- se)  ratio\n")
        for rho, Vn in [(r_, v_) for r_ in (0.0, 0.9) for v_ in (2, 4, 6)]:
            a = np.array([x[3] for x in res if x[:2] == (rho, Vn)]); d = np.array([x[4] for x in res if x[:2] == (rho, Vn)])
            W = Ne_of(N, Vn); se = lambda x: x.std(ddof=1) / np.sqrt(len(x))
            fo.write(f"{rho}  {Vn}   {W:.0f}   {a.mean():.0f} +- {se(a):.0f}   {a.mean()/W:.3f}   "
                     f"{d.mean():.0f} +- {se(d):.0f}   {d.mean()/W:.3f}\n")
    print(open(OUT).read())
