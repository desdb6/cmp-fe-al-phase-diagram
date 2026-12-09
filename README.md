# Fe–Al Phase Diagram from First Principles

Group project for the course **Computational Material Physics** (Universiteit Antwerpen, fall 2026).
We compute formation energies of Fe–Al structures with DFT, fit a cluster expansion to them, and use the result to construct the zero-temperature convex hull and phase diagram of the Fe–Al system.

| | |
|---|---|
| **Authors** | Des De Borger, Ronan Van den Berghe, Wodan de Laat |
| **Course project** | Computational Material Physics, Project 1: Fe–Al |
| **Submitted** | 6 December 2026 |
| **Project video** | [Video link](https://www.compmatphys.org/topics/w12-gallery-of-project-results-2026/) |
| **License** | MIT |

## Overview

The project follows six steps:

1. **Convergence tests**: k-point mesh, `ecutwfc` and `ecutrho` for Fe₇Al
2. **End points**: characterise pure bcc Fe (and D0₃ Fe₃Al) with equation-of-state fits and `vc-relax`
3. **Literature study**
4. **Supercells**: convergence tests and formation energies for bcc Fe and fcc Al in conventional and primitive supercells
5. **Number crunching**: relax many Al decorations of the Fe host lattice (2×2×2 and 3×3×3 supercells) and collect formation energies
6. **Searching smarter**: cluster expansion (with [icet](https://icet.materialsmodeling.org/)) to predict energies of configurations we did not compute

## Method

- **DFT code:** [Quantum ESPRESSO](https://www.quantum-espresso.org/) (`pw.x`), driven from Python through the [ASE](https://wiki.fysik.dtu.dk/ase/) `Espresso` calculator
- **Functional:** PBE, spin-polarised (Fe is magnetic)
- **Smearing:** Marzari–Vanderbilt, 0.02 Ry
- **SCF convergence threshold:** `conv_thr = 1e-9`, `mixing_beta = 0.3`
- **Pseudopotentials** (in `Pseudopotentials/`):
  - Fe: `Fe.paw.pbe.z_16.ld1.psl.v0.2.1`
  - Al: `Al.us.pbe.z_3.ld1.psl.v1.0.0-low`
- **Structure relaxation:** `vc-relax`, run on the UAntwerp CalcUA HPC cluster for the large supercell sets
- **Equations of state:** energy–volume curves and fixed-pressure runs (−100 to +100 kbar) for the structures on the hull, fitted with a Birch–Murnaghan equation of state
- **Cluster expansion:** formation energies of the relaxed supercells are fitted with icet and used to predict the energies of the remaining configurations

Formation energies are computed relative to the pure Fe and pure Al end points, and the convex hull is built from them.

## Repository structure

```
.
├── src/                          Shared Python modules
│   ├── calculations.py             Running the DFT calculations
│   ├── crystal_builder.py          Building structures and supercells
│   ├── cluster_expansion.py        Cluster expansion (icet)
│   ├── parsers.py                  Reading Quantum ESPRESSO output
│   └── utils.py
├── CIF Files/                    Input structures (e.g. Fe7Al-structure.cif) and generated supercells
├── Pseudopotentials/             Pseudopotential files used in all calculations
├── Formation_Energies/           Formation-energy reference data for bcc Fe and fcc Al
├── hpc_test/supercell/           Test run of a supercell calculation on CalcUA
├── Des/                          Des: calculations and HPC scripts
│   ├── step1_convergence/          Step 1: k-mesh and cutoff convergence
│   ├── step2_endpoints/            Step 2: bcc Fe and D0₃ Fe₃Al (SCF series, EoS fits, vc-relax)
│   ├── step4_one_atom_supercells/  Step 4: bcc Fe and fcc Al, conventional and primitive cells
│   ├── step5_numbercrunching/      Step 5: Fe–Al supercell calculations and structure generation
│   ├── hpc_run_one.py              Run a single structure on CalcUA
│   ├── hpc_run_one_bulkmodulus.py  Bulk-modulus run for a single structure
│   ├── run_one.slurm               SLURM job script
│   ├── job_array_bulkmodulus.slurm SLURM job array for the bulk-modulus runs
│   └── hull_structures_plot.py     Plots of the hull structures
├── Ronan/                        Ronan: Step 1 convergence and Step 2 (bcc Fe) calculations and plots
├── Wodan/                        Wodan: EoS runs for the hull structures and HPC run results
│   ├── eos_figure/                 bcc Fe, D0₃, Fe₆Al₂, Fe₂₁Al₆ and Fe₂₃Al₄ under pressure
│   └── Runsresults_hpc/            Results of the CalcUA runs
├── plot_phase_diagram.py         Plots the phase diagram from phase_diagram_data.csv
├── phase_diagram_data.csv        Formation-energy data used for the convex hull
├── Project_Description.pdf       Assignment text
└── *.pdf / *.png                 Figures (see below)
```

### Figures

| File | Content |
|---|---|
| `Phase Diagram` | Convex hull / phase diagram from the DFT data |
| `Phase Diagram Cluster Expansion` | Phase diagram including cluster-expansion predictions |
| `phase_diagram` (`.gif`, `.mp4`) | Animated version of the phase diagram |
| `Predicted_energies` | Cluster-expansion predicted vs. DFT energies |
| `Energy-Mag` | Energy versus magnetisation |
| `eos_comparison` | Equation-of-state comparison |
| `Vegard Law` | Lattice parameter versus composition compared with Vegard's law |

The figures are available as both `.pdf` and `.png`.

## Getting started

### Requirements

- Python 3 with `ase`, `numpy`, `pandas`, `matplotlib` and `icet`
- Quantum ESPRESSO (`pw.x` on your `PATH`); we used version 7.6, including a GPU build on some machines
- The pseudopotentials in `Pseudopotentials/`

```bash
pip install ase numpy pandas matplotlib icet
```

### Reproduce the phase diagram plot

```bash
python plot_phase_diagram.py
```

This reads `phase_diagram_data.csv` and writes the phase diagram figure.

### Run a calculation

The scripts for each step live in the personal folders (for example `Des/step1_convergence`). They build the structure from a CIF file, run `pw.x` through ASE and write results (energy, pressure, total magnetisation, wall time) to CSV files. Shared helper code is in `src/`. Adjust the paths to your pseudopotential directory and your `pw.x` command before running.

For HPC runs, `Des/hpc_run_one.py` runs a single structure with `--settings low|high` and is submitted with `Des/run_one.slurm`. `Des/hpc_run_one_bulkmodulus.py` and `Des/job_array_bulkmodulus.slurm` do the same for the bulk-modulus runs.

## Results

From the DFT formation energies, three structures lie on the convex hull:

- **Fe₃Al** (L1₂)
- **Fe₂₁Al₆** (C2/m)
- **Fe₂₃Al₄**

See the final report for the full discussion.

## Team

| Member | Email |
|---|---|
| Des De Borger | des.deborger@student.uantwerpen.be |
| Ronan Van den Berghe | ronan.vandenberghe@student.uantwerpen.be |
| Wodan de Laat | wodan.delaat@student.uantwerpen.be |

## Acknowledgements

Calculations were run on personal machines and on the CalcUA supercomputer of the University of Antwerpen.

## License

Released under the [MIT License](LICENSE).
