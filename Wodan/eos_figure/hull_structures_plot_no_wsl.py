import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent                              # Wodan/eos_figure
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Des"))  # calculations.py, utils.py

import re
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from calculations import EoSfit
from utils import RY_TO_MEV_CONV

HULL = BASE / "hull_structures"
FOLDER_PATHS = [
    HULL / "bccFe",
    HULL / "Fe23Al4",
    HULL / "Fe21Al6",
    HULL / "Fe6Al2",
    HULL / "D03",
]

LABELS = [
    r"$\mathrm{Fe (BCC)}$" "\n" r"$Im\bar{3}m$",
    r"$\mathrm{Fe_{23}Al_4}$" "\n" r"$I\bar{4}3m$",
    r"$\mathrm{Fe_{21}Al_6}$" "\n" r"$C2/m$",
    r"$\mathrm{Fe_3Al}$" "\n" r"$P4/mmm$ $(L1_2)$",
    r"$\mathrm{Fe_3Al}$" "\n" r"$Fm\bar{3}m$ $(D0_3)$",
]

def n_atoms_from_formula(formula):
    """Al7Fe47 -> 54, Fe6Al2 -> 8, Fe -> 1"""
    return sum(int(n) if n else 1 for n in re.findall(r"[A-Z][a-z]?(\d*)", formula))

fig, axes = plt.subplots(2, 5, figsize=(25, 7), constrained_layout=True)

# VESTA images
for folder_path, ax, label in zip(FOLDER_PATHS, axes[0, :], LABELS):
    img = mpimg.imread(folder_path / "vesta.png")
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(label)

FALLBACK_N_ATOMS = {"bccFe": 2}
#MAG_OVERRIDE = {"bccFe": 4.29}
MAG_OVERRIDE = {}


for i, (folder_path, ax) in enumerate(zip(FOLDER_PATHS, axes[1, :])):
    data_path = folder_path / "ev_curve.csv"
    if not data_path.is_file():
        print(f"Missing: {data_path}")
        ax.axis("off")
        continue

    df = pd.read_csv(data_path)
    eos_fit = EoSfit(df["energy"], df["volume"], output_path=folder_path / "eos_fit")

    n_atoms = mag = e_form = None
    relaxed_path = folder_path / "relaxed_results.csv"
    if relaxed_path.is_file():
        relaxed = pd.read_csv(relaxed_path).iloc[0]
        n_atoms = n_atoms_from_formula(relaxed["formula"])
        mag = relaxed["magnetization"]
        if i > 0:
            e_form = relaxed["formation energy"] * RY_TO_MEV_CONV

    # Fallback for anything still unset (e.g. no relaxed_results.csv)
    if n_atoms is None:
        n_atoms = FALLBACK_N_ATOMS.get(folder_path.name)
    if mag is None and "magnetization" in df.columns:
        mag = df["magnetization"].iloc[df["energy"].to_numpy().argmin()]

    print(folder_path.name, n_atoms, mag)   # debug: remove once it works

    n_atoms = FALLBACK_N_ATOMS.get(folder_path.name, n_atoms)
    mag = MAG_OVERRIDE.get(folder_path.name, mag)

    eos_fit.plot(ax=ax, formation_energy=e_form, legend=False,
                 n_atoms=n_atoms, magnetization=mag)

axes[1, 0].legend(loc="upper right", fontsize=8)

for ax in axes[1, :]:
    if not ax.axison:          # skip panels left blank
        continue
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10))   # evenly spaced "nice" values
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

# Save (before plt.show(), otherwise the figure may be cleared)
fig.savefig(BASE / "eos_comparison.png", dpi=300, bbox_inches="tight")
fig.savefig(BASE / "eos_comparison.pdf", bbox_inches="tight")

plt.show()