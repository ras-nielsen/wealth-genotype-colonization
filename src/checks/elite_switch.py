"""App. H: elite over-reproduction switched off. The elite_equilibrium.py model (rank-matching mixture pairing,
N = 10^4) is run with fertility gradient s = 0.05 or 0.1 for T0 = 1,000 generations, then s is set to 0 and the
population is followed for 20 generations; reference runs have s = 0 throughout. rho = 0.8 and 0.95, 3 replicates.
A panel of further markers and a kinship matrix referenced to its seeding are started 300 generations before the
switch. Recorded every 10 generations from d = -50 and every generation from d = 0 (d = generations since the
switch): the trajectory quantities of elite_equilibrium.py (elite_switch_traj.txt). At d = 0, 2, 4, 6, 8, 12, 20:
the end-point analyses of elite_equilibrium.py for samples of n = N/5 and N/10 (and n = N at d = 0 and 8)
(elite_switch_gwas.txt, elite_switch_h2.txt; column TE = d). Summary: elite_summary.py.
Usage: python elite_switch.py --list | --header | --task i
"""
import os, sys, time, argparse
from collections import deque
import numpy as np
os.environ.setdefault("EE_SLOTS", "4")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import elite_equilibrium as E

OUT = E.OUT
for k in ("traj", "gwas", "h2"):
    setattr(E, f"F_{k.upper()}", os.path.join(OUT, f"elite_switch_{k}.txt"))
T0 = 1000
DAYS = (0, 2, 4, 6, 8, 12, 20)
VSTAR = 0.25


def tasks():
    T = []
    for rep in range(3):
        for rho in (0.8, 0.95):
            for s in (0.05, 0.1, 0.0):
                T.append(dict(N=10000, rho=rho, s=s, pairing="mixture", rep=rep, delta=300,
                              Lseed=200000 if s > 0 else 120000, Ltraj=2000, reseed=400, kin=True))
    return T


def seed_of(t):
    return [30, t["N"] // 1000, int(round(100 * t["rho"])), int(round(1000 * t["s"])), 0, t["rep"]]


def run_task(t):
    t0 = time.time()
    rng = np.random.default_rng(seed_of(t))
    N, rho = t["N"], t["rho"]
    sig = np.sqrt(VSTAR * (1 - rho) / 2)
    w = rng.standard_normal(N) * np.sqrt(VSTAR)
    P = np.zeros((N, N), np.float32); np.fill_diagonal(P, 0.5)
    a0 = float(P.mean(dtype=np.float64)); P -= np.float32(a0); P /= np.float32(1 - a0)
    PD = None; Ge = None
    dlist = deque(maxlen=10); diag = dict(minz=np.nan, fclip=np.nan, rho_real=np.nan, maxcount=0)
    Tend = T0 + max(DAYS)
    for g in range(Tend + 1):
        d = g - T0
        if g == T0 - t["delta"]:
            Ge = E.init_panel(N, t["Lseed"], rng)
            PD = np.zeros((N, N), np.float32); np.fill_diagonal(PD, 0.5)
            a0 = float(PD.mean(dtype=np.float64)); PD -= np.float32(a0); PD /= np.float32(1 - a0)
        if (d >= -50 and d % 10 == 0) or d >= 0:
            yv = E.stdz(w)
            si = np.sort(rng.choice(N, E.NSAMP_TRAJ, replace=False))
            sp = E.spec_stats(E.ped_grm(P, si), E.stdz(w[si]))
            nr2e, He = E.pop_stats(w, Ge)
            Ne = 1 / (2 * np.mean(dlist)) if len(dlist) else np.nan
            E.wr(E.F_TRAJ, f"{E.tag(t)} {d} {E.nr2_ped(P, w):.3f} {Ne:.1f} {E.nr2_ped(PD, w):.3f} {nr2e:.3f} {He:.5f} "
                           f"{w.var():.4f} {float((yv ** 3).mean()):.3f} {diag['rho_real']:.4f} {sp['excess']:.4f} "
                           f"{sp['num']:.4g} {sp['msq']:.4g} {sp['f025']:.4f} {sp['f0625']:.4f} {sp['share1']:.3f} "
                           f"{sp['cor'][0]:.3f} {sp['ev'][0]:.2f}")
        if d in DAYS:
            t["fracs"] = (1, 0.2, 0.1) if d in (0, 8) else (0.2, 0.1)
            ex = dict(NR2_ped=E.nr2_ped(P, w), NR2_pedD=E.nr2_ped(PD, w), NR2_mk=E.pop_stats(w, Ge)[0],
                      Ne_ped=1 / (2 * np.mean(dlist)))
            with E.Slot():
                E.endpoint(t, d, w, Ge, P, PD, ex, rng)
            print(f"{E.tag(t)} d={d} analysed, {time.time() - t0:.0f}s", flush=True)
        if g == Tend:
            break
        s_now = t["s"] if g < T0 else 0.0           # generation T0+1 onward produced without fertility gradient
        w, pm, pf, diag = E.step(w, rho, sig, rng, s_now, t["pairing"])
        P, a = E.kin_update(P, pm, pf); dlist.append(a)
        if PD is not None:
            PD, _ = E.kin_update(PD, pm, pf)
            Ge = E.transmit(Ge, pm, pf, rng)
        if g % 250 == 0:
            print(f"{E.tag(t)} gen {g} {time.time() - t0:.0f}s", flush=True)
    print(f"{E.tag(t)} finished {time.time() - t0:.0f}s", flush=True)


HEAD_TRAJ = """# elite_switch trajectories. gen = generations since the fertility gradient was set to 0 (negative: before;
# s > 0 applied for generations up to and including 0). Columns as elite_equilibrium_traj (see that header):
#  NR2_ped (full-depth pedigree), Ne_ped, NR2_pedD (pedigree referenced to the panel seeding, 300 generations before
#  the switch), NR2_ep H_ep (N mean R^2 and mean 2p(1-p) of that marker panel), Vw skew_w rho_real, and for a random
#  sample of 2000: exc num msq f025 f0625 share1 c1 l1
N rho s pairing rep gen NR2_ped Ne_ped NR2_pedD NR2_ep H_ep Vw skew_w rho_real exc num msq f025 f0625 share1 c1 l1"""

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true"); ap.add_argument("--header", action="store_true")
    ap.add_argument("--task", type=int)
    a = ap.parse_args()
    T = tasks()
    if a.list:
        for i, t in enumerate(T):
            print(i, E.tag(t))
    elif a.header:
        note = "# elite_switch: 'TE' column = generations since the fertility gradient was set to 0\n"
        for fn, h in ((E.F_TRAJ, HEAD_TRAJ), (E.F_GWAS, E.HEAD_GWAS), (E.F_H2, E.HEAD_H2)):
            with open(fn, "w") as fo:
                fo.write(f"# {time.ctime()}\n" + (note if fn != E.F_TRAJ else "") + h + "\n")
    else:
        run_task(T[a.task])
