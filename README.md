# Fe–Al Phase Diagram from First Principles

Group project for the course **Computational Material Physics** (Universiteit Antwerpen, fall 2026).
We compute formation energies of Fe–Al structures with DFT, fit a cluster expansion to them, and use the result to construct the zero-temperature convex hull and phase diagram of the Fe–Al system.

| | |
|---|---|
| **Authors** | Des De Borger, Ronan Van den Berghe, Wodan de Laat |
| **Course project** | Computational Material Physics, Project 1: Fe–Al |
| **Submitted** | 6 December 2026 |
| **License** | MIT |

## Overview

The project follows six steps:

1. **Convergence tests**: k-point mesh, `ecutwfc` and `ecutrho` for Fe₇Al
2. **End points**: characterise pure Fe and pure Al
3. **Literature study**
4. **Supercells**: build Fe–Al supercells (conventional and primitive)
5. **Number crunching**: relax many Al decorations of the Fe host lattice and collect formation energies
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
- **Cluster expansion:** formation energies of the relaxed supercells are fitted with icet and used to predict the energies of the remaining configurations

Formation energies are computed relative to the pure Fe and pure Al end points, and the convex hull is built from them.

## Repository structure

```
.
├── CIF Files/              Input structures (e.g. Fe7Al-structure.cif) and generated supercells
├── Pseudopotentials/       Pseudopotential files used in all calculations
├── Formation_Energies/     Collected formation energies
├── hpc_test/supercell/     Test setup for running supercell calculations on CalcUA
├── Des/  Ronan/  Wodan/    Personal working folders (scripts, logs, analysis per group member)
├── plot_phase_diagram.py   Plots the phase diagram from phase_diagram_data.csv
├── phase_diagram_data.csv  Formation-energy data used for the convex hull
├── Project_Description.pdf Assignment text
└── *.pdf / *.png           Figures (see below)
```

### Figures

| File | Content |
|---|---|
| `Phase Diagram` | Convex hull / phase diagram from the DFT data |
| `Phase Diagram Cluster Expansion` | Phase diagram including cluster-expansion predictions |
| `Predicted_energies` | Cluster-expansion predicted vs. DFT energies |
| `Energy-Mag` | Energy versus magnetisation |
| `eos_comparison` | Equation-of-state comparison |
| `Vegard Law` | Lattice parameter versus composition compared with Vegard's law |

Each figure is available as both `.pdf` and `.png`.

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

Convergence-test and production scripts live in the personal folders (for example `Des/step1_convergence`). They build the structure from a CIF file, run `pw.x` through ASE and write results (energy, pressure, total magnetisation, wall time) to CSV files. Adjust the paths to your pseudopotential directory and your `pw.x` command before running.

For HPC runs, the `hpc_run_one.py` script runs a single structure with `--settings low|high`.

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
