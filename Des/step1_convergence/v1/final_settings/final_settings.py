import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import os, csv
from time import time
import numpy as np
from ase.io import read
from ase.units import GPa
from ase.calculators.espresso import Espresso, EspressoProfile

from src.utils import *

CIF = "CIF Files/Fe7Al-structure.cif"          # adjust to the provided file name
PSEUDO_DIR = "/home/des/cmp-fe-al-phase-diagram/Pseudopotentials"
PSEUDOS = {"Fe": "Fe.paw.pbe.z_16.ld1.psl.v0.2.1",
           "Al": "Al.us.pbe.z_3.ld1.psl.v1.0.0-low"}
ECUTWFC, ECUTRHO = 90, 1080            # keep fixed here; converge these separately

# k-meshes to run, coarse -> fine. Write them as (k1, k2, k3).
KMESH = (4, 4, 4)
OUT = "/home/des/cmp-fe-al-phase-diagram/Des/step1_convergence/final_settings/final_settings.csv"


profile = EspressoProfile(command="mpirun -np 1 /home/des/q-e/bin/pw.x",
                          pseudo_dir=PSEUDO_DIR)

tag = f"{"x".join(str(k) for k in KMESH)}_{ECUTWFC}_{ECUTRHO}"
calc_dir = f"Des/step1_convergence/final_settings/{tag}_sym"
os.mkdir(calc_dir)

atoms = atoms_fe7al(lattice_parameter=2.83)
atoms.set_initial_magnetic_moments(
    [3.0 if s == "Fe" else 0.0 for s in atoms.get_chemical_symbols()])
write_cif(atoms, calc_dir, 'Fe7Al')

atoms.calc = Espresso(
    profile=profile,
    directory=calc_dir,
    pseudopotentials={s: PSEUDOS[s] for s in set(atoms.get_chemical_symbols())},
    input_data={
        "control": {"calculation": "scf", "tstress": True, "tprnfor": True},
        "system": {"ecutwfc": ECUTWFC, "ecutrho": ECUTRHO,
                    "occupations": "smearing", "smearing": "mv",
                    "degauss": 0.02, "nspin": 2},
        "electrons": {"conv_thr": 1e-8, "mixing_beta": 0.3, "electron_maxstep":200},
    },
    kpts=KMESH,
)

tick = time() # Timer
energy = atoms.get_potential_energy()                 # eV
stress = atoms.get_stress(voigt=False)                # eV/Å^3, 3x3
tock = time()

pressure_kbar = -np.trace(stress) / 3 / GPa * 10      # 1 GPa = 10 kbar
moment = read_total_magnetization(calc_dir)           # μB per cell

new = not os.path.exists(OUT)
with open(OUT, "a", newline="") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["k1", "k2", "k3", "ecutwfc", "ecutrho",
                    "energy (eV)", "pressure (kbar)", "moment (muB)", "Wall time"])
    w.writerow([*KMESH, ECUTWFC, ECUTRHO,
                energy, pressure_kbar, moment, tock-tick])
print(f"mesh {tag:>8}  P = {pressure_kbar:8.2f} kbar  m = {moment:.3f} μB",
      flush=True)