# Data and code: random-field Ising model of enantiopurification on defective and stepped surfaces

Companion archive to

> T. Rojas, *Robustness and limits of adsorption-induced enantiopurification on defective and stepped surfaces: a
> random-field Ising study* (manuscript, 2026).

Archived on Zenodo: version 1.2, [doi:10.5281/zenodo.25548827](https://doi.org/10.5281/zenodo.25548827) (1.1:
[doi:10.5281/zenodo.25027558](https://doi.org/10.5281/zenodo.25027558); 1.0:
[doi:10.5281/zenodo.25011312](https://doi.org/10.5281/zenodo.25011312)); all
versions, [doi:10.5281/zenodo.25011311](https://doi.org/10.5281/zenodo.25011311). Cite the version DOI for the exact
files behind the paper.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25548827.svg)](https://doi.org/10.5281/zenodo.25548827)

It holds:
- the exact ground-state solver (minimum cut, Dinkelbach iteration for breakup thresholds);
- the GPU Metropolis, parallel-tempering and thermodynamic-integration code;
- every per-realization result behind the figures and tables of the paper (one JSON line per disorder realization);
- the analysis and figure scripts, and the reports and summaries they wrote.

The physical inputs of the regime map (kink fields, kink densities; Table 1 of the paper) are literature values, cited
in the paper and entered in `stage3/regime_map.py`.

## Versions

- **1.2** (2026-12): the revised manuscript.
  - Tempering and integration repeated for L = 32, 64 and 128 with two separately sampled, non-overlapping regions of configuration space
    (`stage2/results_wall`, `stage2/analysis_wall`; `code/test_wall.py` tests the method against exact enumeration). The
    earlier runs (`results_pt*`) did not restrict the hot starts, so the ordered state could be counted twice. They are kept for
    comparison; the L = 256 runs did not equilibrate and are not used in the revised paper.
  - Breakup fields of kink lines with correlated signs (`stage1/correlated_kinks`).
  - Figures redrawn and renumbered (`manuscript/figures`); the ten figures of the submitted version are in
    `manuscript/figures_submitted`. All simulation sets are listed in `SIMULATIONS.md`.

- **1.1** (2026-12-09): after a check of every cited source, the 3-methylcyclohexanone kink field in
  `stage3/regime_map.py` is 0.22–0.47 J (was 0.22–0.43 J; ΔΔE 0.5–1.1 kJ/mol), and the regime map
  (`figures/regime_map.png`, `manuscript/figures/fig10_regime_map.png`, `stage3/regime_map.json`) is redrawn with it.
  `stage2/tc_validation.py` also prints the deviation of each T_c(p) from the exact values of Zinati, Gori and
  Codello (their Table 6), in standard errors. No simulation data changed.
- **1.0** (2026-12-09): first release.

## Model in one paragraph

Each site of an L × L square lattice holds the R (s = +1) or S (s = −1) enantiomer, or is vacant with probability
1 − p. The Hamiltonian is H = −J Σ_⟨ij⟩ s_i s_j − Σ_i (h + h_0 + h_i) s_i. Here h = k_BT artanh(ee_g) is set by the
gas composition, and h_i are quenched kink fields: Gaussian, random-sign point kinks, or same-sign lines of ℓ kinks
along steps W rows apart. Bonds across a step can be weakened to J′. Energies are in units of J (12.0 meV for aspartic
acid on Cu(111)), and k_BT_c = 2.269 J. The breakup length is fitted as L_b = C exp(A J²/Δ_eff²), with
Δ_eff² = ρ ℓ h_k².

## Layout

| Path | Content |
|---|---|
| `pilot/rfim_gs.py` | Exact ground states: Boykov–Kolmogorov max-flow (PyMaxflow), integer capacities, int32 and wide (float64, scale up to 10⁹) modes; Dinkelbach iteration for the breakup threshold Δ*; sublattice gauge for J < 0 |
| `pilot/test_bruteforce.py`, `pilot/test_wide.py` | Solver tests against exhaustive enumeration (420 instances) and of the wide mode |
| `pilot/g1_pilot.py`, `g1_analyze.py`, `a3_*.py`, `check_breakup_size.py`, `compare_seppala_alava.py` | Gate G1: the clean 2D RFIM breakup law against Seppälä and Alava; the dilution criteria (A3) |
| `code/disorder.py` | Disorder generators: vacancies, Gaussian and bimodal fields, point kinks, kink lines along [10] or [11], cross-step couplings; seeds |
| `code/mc_square.py`, `code/mc_gpu.py` | Checkerboard Metropolis: CPU reference and batched GPU kernel (PyTorch); Onsager helpers |
| `code/pt_gpu.py`, `code/ti.py`, `code/kaufman.py` | Replica exchange, thermodynamic-integration quadrature, exact finite-L Ising ln Z (Kaufman) |
| `code/analysis.py`, `code/sethna.py` | Breakup fits with parametric-bootstrap errors; zero-temperature hysteresis (Sethna) |
| `code/test_*.py` | GPU kernel against the CPU reference spin for spin; tempering against exact enumeration; Stage 1 helpers |
| `gates/` | Gates G2 (clean model: Onsager, T_c, the Entropy 2022 data), G2-GPU and G3/G3b (equilibration), with their results |
| `stage1/stage1.py` | Stage 1 driver: exact T = 0 ground states, breakup thresholds, dilution grids, T = 0 amplification |
| `stage1/s1_analyze.py` | Stage 1 analysis → `stage1/analysis/s1_report.txt`, `s1_summary.json` (Table 3 fits) |
| `stage1/dilution_cap_fig.py`, `p1_grid.py`, `rho_check.py`, `snapshots_fig.py` | Wall tension under dilution (min-cut), the p = 1 grids, the ρ = 0.025 line test, ground-state snapshots (Fig. 2) |
| `stage1/results_hpc/`, `stage1/results_local/` | Stage 1 results, one file per configuration (`<config>.jsonl`) |
| `stage2/stage2.py` | Stage 2 driver (GPU Metropolis): main and weak finite-T sets, amplification above T_c, ee_s(ee_g), T_c(p) |
| `stage2/pt_run.py`, `stage2/ti_run.py` | Parallel tempering and the thermodynamic-integration branch runs; ladders in `pt_ladders*.json` |
| `stage2/s2_analyze.py`, `ti_analyze.py`, `tc_validation.py`, `sigma_length_check.py` | Stage 2 analysis: plain runs and T_c(p); equilibrium state from tempering and integration (T*_m); T_c(p) against Zinati, Gori and Codello; the σ(T) breakup-length estimate |
| `stage2/results_hpc/` | Plain Metropolis runs (`main`, `weak`, `amp`, `ees`, `tc_*`), with snapshots |
| `stage2/results_pt/`, `results_pt128x/`, `results_pt256/` | Tempering and integration: L ≤ 128 (ladder to T = 1.5), L = 128 kink lines (ladder to T = 0.8), L = 256 |
| `stage2/results_wall/`, `ti_analyze_wall.py`, `wall_checks.py`, `phi_direct_*.py`, `k18_check.py` | Tempering and integration of the revised paper (Table 4, Fig. 6) and its checks → `stage2/analysis_wall/` |
| `stage1/correlated_kinks/` | Kink lines with correlated signs: driver, results, analysis, size of the first reversal |
| `stage2/analysis*/` | Reports and summaries of the three tempering runs (`ti_report.txt`, `ti_summary.json`) and of the plain runs |
| `stage3/regime_map.py` | Regime map in physical units (Fig. 8) → `regime_map.json`, `regime_map_report.txt` |
| `stage3/build_ladders_*.py` | Temperature ladders of the L = 128 extension and the L = 256 runs |
| `stage3/review_checks.py` | The numbers added in the pre-submission review (Appendices B and E of the submitted version, Table 3 errors) → `review_checks.json` |
| `manuscript/paper_figures.py` | Figs. 1 and 3–7 at print size from the stored results; `old*` names draw the figures of the submitted version |
| `manuscript/render_surface.py` | Fig. 1a, the stepped fcc(111) surface (OVITO) |
| `manuscript/figures/` | The figures of the paper |
| `figures/` | Working figures written by the gate and analysis scripts |
| `hpc/` | Slurm scripts and job logs of the cluster runs, kept verbatim as records; they contain the cluster paths |

## Result files

Every `.jsonl` file has one line per disorder realization, written as each one finished. The keys are:
- `config`, `L` and `k` (realization index): these fix the disorder seed (`SeedSequence([20261207, crc32(family), L, k])`, shared by both stages);
- `meta`, the disorder parameters.

Stage 1 lines add the breakup threshold (`deff_star`, from Dinkelbach iteration) or the ground-state observables on a
field grid. Stage 2 lines add per-temperature arrays: `T`, `m`, `am` (|m|), `m2`, `m4`, `E`, `E2`, `q` (overlap with
the ground state), errors, and the first half of the measuring window (`*_w0`). Tempering lines also carry swap
acceptance (`acc`) and round trips (`trips`). Integration lines (`ti.jsonl`) carry the branch (`ord`, `high`), its
ground-state energy and the minimum overlap `qmin`.

## Reproducing the numbers and figures

```bash
pip install numpy scipy matplotlib pillow        # analysis; versions used: see below
python stage1/s1_analyze.py                      # Table 3, breakup fits, Stage 1 report
python stage1/rho_check.py
python stage2/s2_analyze.py                      # plain runs, T_c(p), amplification
python stage2/ti_analyze.py                      # tempering + integration, L <= 128 (stage2/analysis/)
TI_OUT=stage2/analysis_pt128x python stage2/ti_analyze.py stage2/results_pt128x
TI_OUT=stage2/analysis_pt256  python stage2/ti_analyze.py stage2/results_pt256
python stage2/tc_validation.py
python stage2/sigma_length_check.py
PAPER=1 python stage3/regime_map.py              # Fig. 8
python stage3/review_checks.py                   # review-round numbers
python manuscript/paper_figures.py               # Figs. 1, 3-7
```

- **Hardware:** the analysis runs on a CPU in minutes.
- **Extra packages:** `stage1/snapshots_fig.py` (Fig. 2) and `stage1/dilution_cap_fig.py` recompute ground states and
  need PyMaxflow. `manuscript/render_surface.py` needs OVITO 3.17 (`pip install ovito`).
- **Running the simulations:** `stage1/stage1.py` runs on CPUs; `stage2/*.py` need a CUDA GPU. The production runs used
  about 65 core-hours on the CPU nodes and about 12 A100 GPU-hours of the Universidad de Costa Rica cluster.
- **Reproducibility check:** the archive was tested by re-running `review_checks.py`, `paper_figures.py` and
  `regime_map.py` from this copy. They reproduce the stored `review_checks.json` and every figure of the paper pixel
  for pixel.

## Software versions

- **Simulations (cluster):** Python 3.12, PyMaxflow 1.3.2, NumPy 2.5.1, PyTorch 2.13.0 (CUDA 13.0).
- **Analysis and figures:** Python 3.11.15, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.1, Pillow; OVITO 3.17.0 (Fig. 1a
  only).

## Licences

- **Code** (`*.py`, `*.sh`, `*.slurm`): MIT licence; see `LICENSE`.
- **Results, reports and figures:** CC BY 4.0; see `LICENSE-DATA`.

## Contact

Tomas Rojas (ORCID 0000-0001-5745-4255), CICIMA and Sede de Occidente, Universidad de Costa Rica,
tomas.rojas_s@ucr.ac.cr.
