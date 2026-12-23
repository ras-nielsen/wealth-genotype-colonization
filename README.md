# Colonization, assortative mating, and non-causal genotype associations with wealth

Code that reproduces every figure and every numerical result in

> Nielsen, R. *Colonization, assortative mating, and non-causal genotype
> associations with wealth and other social traits.* (manuscript)

The code is individual-based simulation plus closed-form calculation, in Python 3 with
numpy, scipy, matplotlib and pandas only.

## Quick start

```
pip install -r requirements.txt
python run_all.py --quick     # closed-form numbers, all figures, tables from stored cluster outputs, ~2 min
python run_all.py             # + all simulation checks, ~30 min on 5 cores
python run_all.py --full      # + regenerate the equilibrium data (into results/data/), <1 min more
```

`python run_all.py --list` lists the steps. `--only NAME` runs a single step (it
can be repeated), and `--cores N` sets the number of cores used by the parallel
checks (default: min(8, available)).

All output goes to `results/`:

| Folder | Contents |
|---|---|
| `results/figures/` | the six figure PDFs of the paper |
| `results/numbers/paper_numbers.txt` | every closed-form number quoted in the text, with the formula used |
| `results/checks/` | simulation checks quoted in the text and appendices, the stored outputs of the cluster runs, and their summaries (tables) |
| `results/logs/` | everything each step printed (e.g. `verify.txt`) |
| `results/run_log.txt` | one line per step: start time, run time, exit status |

Seeds are fixed in every script, so output is deterministic up to floating-point order.
Figure layout can differ at the sub-pixel level between matplotlib backends
(e.g. `macosx` vs. `Agg`) because `tight_layout` uses the backend's text metrics;
the plotted data are unaffected.

## Model (all simulations share this implementation, `src/newsims.py`)

There are N = 2·n_pairs individuals. Each has a wealth w and an ancestry fraction
pi. Founders: a fraction f has (w, pi) = (1, 1), the rest (0, 0). Each generation
goes through three steps.

- **Pairing (mixture assortment).** Individuals are split at random into two
  pools of n_pairs, and each pool is sorted by wealth. A uniformly random subset
  of round(rho·n_pairs) ranks is rank-matched across the two pools; the remaining
  ranks are paired at random. This gives a spousal wealth correlation of rho.
- **Transmission.**
  - Offspring wealth = midparent wealth + a Gaussian non-inherited component
    with variance (1 − rho)·V*_w / 2, which keeps the wealth variance V_w
    stationary.
  - pi = the midparent value (infinite-genome limit).
  - Marker genotypes are transmitted Mendelian from the parents.
  - Founders carry two independent allele copies drawn from their group's
    allele frequency (pA, pB, differentiated by F_ST,0 in the form of Reynolds
    et al. 1983).
- **Offspring numbers.** The n_pairs pairs produce the N offspring of the next
  generation, with multinomial counts (total N) and probabilities proportional
  to pair weights.
  - Equal weights give a variance in pair offspring number of V_n = 2. This is
    the diploid Wright–Fisher value, with effective size N_e = 4N/(2 + V_n) = N.
  - With a fertility gradient s, the weights are
    max(0.05, 1 + s·(midparent wealth − mean)/sd).
  - For V_n > 2, the probabilities are first drawn from a symmetric Dirichlet
    distribution (Dirichlet-multinomial counts).

**Per-locus statistics.** Before averaging across loci, each locus is
sign-oriented by sign(pB − pA). Without this, the ±sqrt(F_ST,0) effects cancel.

**Repeated colonization** (`src/newsims2_inv.py`). Every T generations, a
random fraction f of residents is replaced by immigrants.
- The immigrants come from an independent source population, differentiated by
  F_ST,0 at all L loci.
- Their wealth is the population mean + 3 SD.

## Steps, outputs, and where they appear in the paper

| Step (`src/…`) | Output | Paper | Runtime* |
|---|---|---|---|
| `paper_numbers.py` | `numbers/paper_numbers.txt`: half-lives, mixing–drift equilibria, r*², SNP-heritability crossover times, χ² and PCA margins, T*, cycle averages, Norman and Americas calibrations, local floors | all sections | seconds |
| `analytic_figures.py` | `fig_am.pdf`, `fig_chi_h2.pdf`, `app_fst0_corr.pdf` | Secs. 2.3, 2.8, App. B | 0.6 min |
| `newsims.py` (`--full` only) | `equil.npy` (mixing–drift equilibrium data, written to `results/data/`; the stored copy used by default is in `data/`) | Fig. floor | 0.6 min |
| `newsims2.py` | `fig_floor.pdf` | Sec. 2.2 | 0.3 min |
| `newsims2_inv.py` | `fig_invasions.pdf`, `invasions_run.txt` | Sec. 2.5 | 0.4 min |
| `verify.py` | `logs/verify.txt`: GWAS E[χ²] at the mixing–drift equilibrium (4 seeds) | App. C | 0.1 min |
| `checks/invasions_check.py` | `invasions_check.txt`: moment recursion vs. simulation, 4 seeds | App. E | 1.4 min |
| `checks/floor_vn.py` | `floor_vn.txt`: mixing–drift equilibrium at V_n = 2, 4, 6 | App. C | 0.4 min |
| `checks/matched_q.py` | `matched_q.txt`: wealth correlation of rank-matched spouses, AR(1) coefficient, finite-population correction | App. C | 0.4 min |
| `checks/ne_het.py` | `ne_het.txt`: N_e from the decay of heterozygosity vs. 4N/(2 + V_n) | App. C | 5.9 min |
| `checks/floor_trend.py` | `floor_trend.txt`: stability of the equilibrium over 1,200 generations | App. C | 0.3 min |
| `selection_markers.py` (steps `selection_mixture`, `selection_noisy`, `selection_fig`) | `selection_markers_mixture.txt/_runs.npz`, `selection_markers_noisy.txt/_runs.npz` (N_e and N·E[R²] under wealth-dependent fertility, rank matching and noisy rank matching, 20 seeds), `fig_selection_fertility.pdf` | Sec. 2.4, App. D | not timed (longest step) |
| `checks/h2_reps.py` | `h2_reps.txt`: apparent SNP heritability, 30 replicates, vs. Eq. (h2) | App. B | 0.9 min |
| `checks/h2_finiteN.py` | `h2_finiteN.txt`: apparent SNP heritability at N = 10^4 (L = 500, 2,000) and 20,000, 10 replicates each, vs. Eq. (h2) | Sec. 2.8, App. B | ~10 min |
| `checks/he_merger.py` | `he_merger.txt`: Haseman-Elston SNP heritability after a merger, with and without ancestry adjustment (N = 10^4, n = 4,000) | Sec. 2.9, App. H | 0.8 min |
| `checks/pgs_sim.py` | `pgs_sim.txt`: polygenic-score R^2 with and without ancestry adjustment after a merger (N = 10^4, 10 replicates) | Sec. 2.9, App. H | 0.8 min |
| `checks/gwas_equilibrium.py` (`GE_MODE=lg` for 50,000 further markers) | `gwas_equilibrium.txt`, `gwas_equilibrium_lg.txt` (+ `_traj`): single-marker association tests (uncorrected, 10 PCs, LMM, genomic control) at the mixing–drift equilibrium and under repeated colonization, N = 10^4, 3 replicates | App. H | cluster (hours) |
| `checks/gwas_summary.py` | `gwas_summary.txt` (from the stored `gwas_equilibrium*.txt`) | Table tab:gwaseq, App. H | seconds |
| `checks/h2_equilibrium.py` | `h2_equilibrium.txt` (+ `_traj`): Haseman–Elston and REML SNP heritability at the equilibrium, ± 10 PCs, N = 10^4 and 5·10^4, 3 replicates | App. H | cluster (hours) |
| `checks/h2_summary.py` | `h2_summary.txt` (from the stored `h2_equilibrium.txt`) | Table tab:hepc, App. H | seconds |
| `checks/elite_equilibrium.py`, `checks/elite_switch.py` | `elite_equilibrium_{traj,clan,gwas,h2}.txt`, `elite_switch_{traj,gwas,h2}.txt`: elite over-reproduction run 4,000 generations (4 replicates), and switched off at generation 1,000 (3 replicates) | App. H | cluster (days) |
| `checks/elitestruct_summary.py`, `checks/elite_summary.py` | `elitestruct_summary.txt`, `elite_summary.txt` (from the stored `elite_*.txt`) | Tables tab:elitestruct, tab:elitegwas, App. H | seconds |
| `checks/fig3_longrun.py` | `fig3_longrun_traj.txt`: the settings of Fig. selection run to 4,000 generations (4 replicates; cluster, hours); `fig3_longrun_summary.txt` (step `fig3_longrun_summary`, from the stored trajectories) | Sec. 2.4, App. D | seconds (summary) |
| `checks/top1_partner.py` | `top1_partner.txt`: probability that a top-1% individual's partner is top-1%, rank vs. noisy rank matching | App. D | <1 min |
| `checks/mate_corr_early.py` | `mate_corr_early.txt`: mates' wealth correlation in generations 0–7 after a merger, rank vs. noisy rank matching | Fig. selection caption | <1 min |

\*Measured on an Apple-silicon laptop; the checks use 8 cores.

## Repository layout

```
run_all.py          driver
requirements.txt
LICENSE             MIT
src/                simulation engine, figure scripts, paper_numbers.py
src/checks/         simulation checks
data/               precomputed mixing–drift equilibrium data (equil.npy)
results/            outputs of run_all.py, including the stored outputs of the cluster runs
                    (results/logs/, results/run_log.txt and results/data/ are not version-controlled)
```

Each script can also be run on its own from `src/`, e.g. `cd src; python newsims2.py`.
It then writes to the current directory unless `RESULTS_DIR` is set.

**Cluster runs.** `gwas_equilibrium.py`, `h2_equilibrium.py`, `elite_equilibrium.py`, `elite_switch.py` and
`fig3_longrun.py` are not run by `run_all.py`; their stored outputs are in `results/checks/`, and the summary
steps above produce the tables from them. To rerun one (output to `$RESULTS_DIR/checks/`):

```
cd src/checks
export RESULTS_DIR=../../results
python elite_equilibrium.py --header              # writes the output headers
python elite_equilibrium.py --list                # one line per task: index, setting
python elite_equilibrium.py --task 0              # one task (one replicate of one setting); run all indices
```

## License

MIT (see `LICENSE`).
