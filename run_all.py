#!/usr/bin/env python3
"""Reproduce all analyses and figures of the paper.

    python run_all.py            # everything except regenerating data/*.npy (uses the stored copy)
    python run_all.py --quick    # closed-form numbers, figures and summaries of stored cluster outputs (~2 min)
    python run_all.py --full     # everything, including regenerating data/*.npy (newsims.py)
    python run_all.py --only h2_reps [--only verify ...]
    python run_all.py --cores 4  # cores for the parallel checks (default min(8, available))
    python run_all.py --list     # list the steps

Outputs go to results/: figures/ (PDFs), numbers/ (paper_numbers.txt), checks/
(simulation checks and summaries), logs/ (each step's printed output) and run_log.txt (one line
per step: start, run time, exit status, written as the run proceeds).
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(ROOT, "src")
RES = os.path.join(ROOT, "results")

# name: (script relative to src/, output subfolder of results/, group[, extra env[, args]])
STEPS = {
    "paper_numbers":    ("paper_numbers.py",           "numbers", "quick"),
    "analytic_figures": ("analytic_figures.py",        "figures", "quick"),
    "newsims":          ("newsims.py",                 "data",    "full"),
    "newsims2":         ("newsims2.py",                "figures", "quick"),
    "newsims2_inv":     ("newsims2_inv.py",            "figures", "quick"),
    "verify":           ("verify.py",                  "checks",  "default"),
    "invasions_check":  ("checks/invasions_check.py",  "checks",  "default"),
    "floor_vn":         ("checks/floor_vn.py",         "checks",  "default"),
    "matched_q":        ("checks/matched_q.py",        "checks",  "default"),
    "ne_het":           ("checks/ne_het.py",           "checks",  "default"),
    "floor_trend":      ("checks/floor_trend.py",      "checks",  "default"),
    "h2_reps":          ("checks/h2_reps.py",          "checks",  "default"),
    "h2_finiteN":       ("checks/h2_finiteN.py",       "checks",  "default"),
    "he_merger":        ("checks/he_merger.py",        "checks",  "default"),
    "pgs_sim":          ("checks/pgs_sim.py",          "checks",  "default"),
    "top1_partner":     ("checks/top1_partner.py",     "checks",  "default"),
    "mate_corr_early":  ("checks/mate_corr_early.py",  "checks",  "default"),
    "selection_mixture": ("selection_markers.py",      "figures", "default", {"PAIRING": "mixture"}),
    "selection_noisy":   ("selection_markers.py",      "figures", "default", {"PAIRING": "noisy"}),
    "selection_fig":     ("selection_markers.py",      "figures", "default", {}, ["--plot"]),
    # summaries of the stored cluster outputs in results/checks/ (RESULTS_DIR = results/)
    "gwas_summary":        ("checks/gwas_summary.py",        ".", "quick"),
    "h2_summary":          ("checks/h2_summary.py",          ".", "quick"),
    "elitestruct_summary": ("checks/elitestruct_summary.py", ".", "quick"),
    "elite_summary":       ("checks/elite_summary.py",       ".", "quick"),
    "fig3_longrun_summary": ("checks/fig3_longrun.py",       ".", "quick", {}, ["--summary"]),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--quick", action="store_true", help="numbers, figures and summaries only")
    g.add_argument("--full", action="store_true", help="also regenerate data/*.npy")
    g.add_argument("--only", action="append", choices=list(STEPS), help="run only the named step(s)")
    ap.add_argument("--cores", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    a = ap.parse_args()

    if a.list:
        for k, (s, o, grp, *_) in STEPS.items():
            print(f"{k:20s} src/{s:32s} -> results/{o if o != '.' else 'checks':8s} ({grp})")
        return
    if a.only:
        todo = [k for k in STEPS if k in a.only]
    else:
        groups = {"quick"} if a.quick else {"quick", "default"} | ({"full"} if a.full else set())
        todo = [k for k, v in STEPS.items() if v[2] in groups]

    # long-run data: regenerated into results/data with --full (or --only newsims), else data/
    regen = "newsims" in todo
    data_dir = os.path.join(RES, "data") if regen else os.path.join(ROOT, "data")

    os.makedirs(os.path.join(RES, "logs"), exist_ok=True)
    runlog = open(os.path.join(RES, "run_log.txt"), "a")
    runlog.write(f"\n# run started {time.strftime('%Y-%m-%d %H:%M:%S')}: {' '.join(todo)} (cores = {a.cores})\n")
    runlog.flush()
    t_all = time.time()
    for k in todo:
        script, sub, _, *extra = STEPS[k]
        xenv = extra[0] if extra else {}
        xargs = extra[1] if len(extra) > 1 else []
        outdir = os.path.normpath(os.path.join(RES, sub)) if sub != "data" else data_dir
        os.makedirs(outdir, exist_ok=True)
        env = dict(os.environ, RESULTS_DIR=outdir, DATA_DIR=data_dir, N_CORES=str(a.cores),
                   PYTHONPATH=SRC, **xenv)
        print(f"[{time.strftime('%H:%M:%S')}] {k} ...", flush=True)
        t0 = time.time()
        with open(os.path.join(RES, "logs", k + ".txt"), "w") as lf:
            rc = subprocess.call([sys.executable, os.path.join(SRC, script)] + xargs, cwd=SRC, env=env,
                                 stdout=lf, stderr=subprocess.STDOUT)
        dt = time.time() - t0
        msg = f"{k:18s} started {time.strftime('%H:%M:%S', time.localtime(t0))}  {dt/60:6.1f} min  exit {rc}"
        print("    " + msg, flush=True)
        runlog.write(msg + "\n"); runlog.flush()
        if rc != 0:
            print(f"step {k} failed; see results/logs/{k}.txt", file=sys.stderr)
            sys.exit(rc)
    runlog.write(f"# all done in {(time.time() - t_all)/60:.1f} min\n")
    print(f"done in {(time.time() - t_all)/60:.1f} min; outputs in results/")


if __name__ == "__main__":
    main()
