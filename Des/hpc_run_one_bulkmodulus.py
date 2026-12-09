"""
Script to run a vcrelax given an cif file for parallel job array hpc calculations

Author: Des De Borger
Email: des.deborger@student.uantwerpen.be
Last modified: 12/11/2026
"""

import os
from pathlib import Path
import argparse
from datetime import datetime
import sys
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import *
from src.calculations import run_calculation, VC_RELAX_SETTINGS_HIGH, VC_RELAX_SETTINGS_LOW, SCF_SETTINGS_HIGH, SCF_SETTINGS_LOW, SCF_SETTINGS_LOWER
from src.crystal_builder import read_cif
from dataclasses import replace

# Parse input cif and output folder
parser = argparse.ArgumentParser(
    prog="run_one",
    description="Run one vc-relax calculation of a pressure series for a given cif file.",
)
parser.add_argument("--cif", required=True, help="Input CIF file")
parser.add_argument("--output_dir", required=True, help="Base output folder")
parser.add_argument("--p_max", type=float, required=True,
                    help="Maximum |pressure| (kbar); range is -p_max .. +p_max")
parser.add_argument("--n_points", type=int, default=8,
                    help="Number of pressure points, zero excluded (must be even, default 8)")
parser.add_argument("--index", type=int, required=True, help="Pressure point index (0-based)")
parser.add_argument("--bulk_modulus_guess", type=float, help="Initial guess for the bulk modulus (GPa)")
parser.add_argument("--settings", choices=["low", "high"], default="low",
                    help="Calculation settings: 'low' (default) or 'high'")
parser.add_argument("--type", choices=["pressure", "volume"], default="pressure",
                    help="Type of calculation (target pressure vs fixed volume)'")
args = parser.parse_args()


# Pressure for this array task
if args.n_points < 2 or args.n_points % 2 != 0:
    sys.exit(f"n_points must be an even number >= 2 (got {args.n_points})")
if not 0 <= args.index < args.n_points:
    sys.exit(f"Index {args.index} out of range for {args.n_points} points")
# Symmetric equidistant grid with N+1 points (0 in the middle), then drop the 0 point
if args.type == "pressure":
    grid = np.linspace(-args.p_max, args.p_max, args.n_points + 1)
    pressures = np.delete(grid, args.n_points // 2)
    pressure = float(pressures[args.index])
elif args.type == "volume":
    volume_ratios = np.linspace(1 - args.p_max, 1 + args.p_max, args.n_points + 1)
    volume_ratio = float(volume_ratios[args.index])

# Load and rescale the structure if needed
structure = read_cif(args.cif)
if args.type == "pressure" and args.bulk_modulus_guess is not None:
    pressure_gpa = pressure * 0.1  # kbar -> GPa
    volume_ratio = 1.0 - pressure_gpa / args.bulk_modulus_guess
    structure.set_cell(structure.cell * volume_ratio ** (1 / 3), scale_atoms=True)
elif args.type == "volume":
    structure.set_cell(structure.cell * volume_ratio ** (1 / 3), scale_atoms=True)

# Change the target pressure
if args.type == "pressure":
    settings = VC_RELAX_SETTINGS_LOW if args.settings == "low" else VC_RELAX_SETTINGS_HIGH
    settings_targetpress = replace(settings, target_press=pressure)
elif args.type == "volume":
    settings = SCF_SETTINGS_LOW if args.settings == "low" else SCF_SETTINGS_HIGH

# Per-pressure output folder
if args.type == "pressure":
    calc_dir = Path(args.output_dir) / f"P_{pressure:+.1f}kbar"
else:
    calc_dir = Path(args.output_dir) / f"V_{volume_ratio:.3f}"
os.makedirs(calc_dir, exist_ok=True)

if args.type == "pressure":
    print(f"[{datetime.now():%H:%M:%S}] Starting vc-relax for {args.cif} at {pressure:.2f} kbar "
        f"(point {args.index + 1}/{args.n_points})")
    run_calculation(structure, settings_targetpress, calc_dir=str(calc_dir))
    print(f"[{datetime.now():%H:%M:%S}] Finished relaxing {args.cif} at {pressure:.2f} kbar")
elif args.type == "volume":
    print(f"[{datetime.now():%H:%M:%S}] Starting scf for {args.cif} "
            f"(point {args.index + 1}/{args.n_points})")
    run_calculation(structure, settings, calc_dir=str(calc_dir))
    print(f"[{datetime.now():%H:%M:%S}] Finished calculating {args.cif}")