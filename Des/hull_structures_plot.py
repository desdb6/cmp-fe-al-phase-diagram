import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import re
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from src.calculations import EoSfit
from src.utils import RY_TO_MEV_CONV

FOLDER_PATHS = [
    Path(r"CIF Files\hull_structures\bccFe"),
    Path(r"CIF Files\hull_structures\Fe23Al4"),
    Path(r"CIF Files\hull_structures\Fe21Al6"),
    Path(r"CIF Files\hull_structures\Fe6Al2"),
    Path(r"CIF Files\hull_structures\D03"),
]

LABELS = [
    r"$\mathrm{Fe (BCC)}$" "\n" r"$Im\bar{3}m$",
    r"$\mathrm{Fe_{23}Al_4}$" "\n" r"$I\bar{4}3m$",
    r"$\mathrm{Fe_{21}Al_6}$" "\n" r"$C2/m$",
    r"$\mathrm{Fe_6Al_2}$" "\n" r"$P4/mmm$ $(L1_2)$",
    r"$\mathrm{Fe_{12}Al_4}$" "\n" r"$Fm\bar{3}m$ $(D0_3)$",
]

def n_atoms_from_formula(formula):
    """Al7Fe47 -> 54, Fe6Al2 -> 8, Fe -> 1"""
    return sum(int(n) if n else 1 for n in re.findall(r"[A-Z][a-z]?(\d*)", formula))

def n_fe_from_formula(formula):
    """Number of Fe atoms: Al7Fe47 -> 47, Fe6Al2 -> 6, Fe -> 1"""
    match = re.search(r"Fe(\d*)", formula)
    if match is None:
        return 0
    return int(match.group(1)) if match.group(1) else 1

fig, axes = plt.subplots(2, 5, figsize=(25, 7), constrained_layout=True)

# VESTA images
for folder_path, ax, label in zip(FOLDER_PATHS, axes[0, :], LABELS):
    img = mpimg.imread(folder_path / "vesta.png")
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(label)

FALLBACK_N_ATOMS = {"bccFe": 2}
FALLBACK_N_FE = {"bccFe": 2}
MAG_OVERRIDE = {"bccFe": 4.29}

for i, (folder_path, ax) in enumerate(zip(FOLDER_PATHS, axes[1, :])):
    data_path = folder_path / "ev_curve.csv"
    if not data_path.is_file():
        print(f"Missing: {data_path}")
        ax.axis("off")
        continue

    df = pd.read_csv(data_path)
    eos_fit = EoSfit(df["energy"], df["volume"], output_path=folder_path / "eos_fit")

    n_atoms = n_fe = mag = e_form = None
    relaxed_path = folder_path / "relaxed_results.csv"
    if relaxed_path.is_file():
        relaxed = pd.read_csv(relaxed_path).iloc[0]
        n_atoms = n_atoms_from_formula(relaxed["formula"])
        n_fe = n_fe_from_formula(relaxed["formula"])
        mag = relaxed["magnetization"]
        if i > 0:
            e_form = relaxed["formation energy"] * RY_TO_MEV_CONV

   # Fallback for anything still unset
    if n_atoms is None:
        n_atoms = FALLBACK_N_ATOMS.get(folder_path.name)

    if mag is None and "magnetization" in df.columns:
        mag = df["magnetization"].iloc[df["energy"].to_numpy().argmin()]

    if n_fe is None and relaxed_path.is_file():
        n_fe = n_fe_from_formula(relaxed["formula"])

    if n_atoms is None:
        n_atoms = FALLBACK_N_ATOMS.get(folder_path.name)

    if n_fe is None:
        n_fe = FALLBACK_N_FE.get(folder_path.name)

    # Manual overrides (convert to magnetization per atom)
    mag = MAG_OVERRIDE.get(folder_path.name, mag)

    eos_fit.plot(ax=ax, formation_energy=e_form, legend=False,
                 n_atoms=n_atoms, n_fe=n_fe, magnetization=mag)

axes[1, 0].legend(loc="upper right", fontsize=8)

for ax in axes[1, :]:
    if not ax.axison:          # skip panels left blank
        continue
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10))   # evenly spaced "nice" values
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

# Save (before plt.show(), otherwise the figure may be cleared)
fig.savefig("eos_comparison.png", dpi=300, bbox_inches="tight")
fig.savefig("eos_comparison.pdf", bbox_inches="tight")

plt.show()