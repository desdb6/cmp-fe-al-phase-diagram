import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib.pyplot as plt
import matplotlib.image as mpimg
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
import numpy as np
import pandas as pd
from calculations import EoSfit
from utils import RY_TO_MEV_CONV

FOLDER_PATHS = [
    Path(r"CIF Files\hull_structures\bccFe"),
    Path(r"CIF Files\hull_structures\Fe6Al2"),
    Path(r"CIF Files\hull_structures\Fe21Al6"),
    Path(r"CIF Files\hull_structures\Fe23Al4"),
]

LABELS = [
    r"$\mathrm{Fe (BCC)}$" "\n" r"$Im\bar{3}m$",
    r"$\mathrm{Fe_6Al_2}$" "\n" r"$P4/mmm$ $(L1_2)$",
    r"$\mathrm{Fe_{21}Al_6}$" "\n" r"$C2/m$",
    r"$\mathrm{Fe_{23}Al_4}$" "\n" r"$I\bar{4}3m$",
]

fig, axes = plt.subplots(2, 4, figsize=(20, 7), constrained_layout=True)

# VESTA images
for folder_path, ax, label in zip(FOLDER_PATHS, axes[0, :], LABELS):
    img = mpimg.imread(folder_path / "vesta.png")
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(label)

# EoS fits
for folder_path, ax in zip(FOLDER_PATHS[1:], axes[1, 1:]):
    data_path = folder_path / "ev_curve.csv"
    output_path = folder_path / "eos_fit"
    if not data_path.is_file():
        print(f"Missing: {data_path}")
        ax.axis("off")          # leave the panel blank
        continue
    formation_energy_path = folder_path / "relaxed_results.csv"
    relaxed_df = pd.read_csv(formation_energy_path)
    df = pd.read_csv(data_path)
    eos_fit = EoSfit(df["energy"], df["volume"], output_path=output_path)
    ax = eos_fit.plot(ax=ax, formation_energy=relaxed_df["formation energy"].iloc[0] * RY_TO_MEV_CONV, legend=False)

bccfe_path = Path(r"CIF Files\hull_structures\bccFe")
data_path = bccfe_path / "ev_curve.csv"
output_path = bccfe_path / "eos_fit"
df = pd.read_csv(data_path)
eos_fit = EoSfit(df["energy"], df["volume"], output_path=output_path)
eos_fit.plot(ax=axes[1, 0], legend=False)

axes[1, 0].legend(loc="upper right", fontsize=8)
axes[1, 0].set_title(rf"$V_0$ = {eos_fit.results["V0"].iloc[0]/ 10:.2f} Å$^3$,  $B_0$ = {eos_fit.results["B0"].iloc[0]/ 10:.2f} GPa", fontsize=8)

# Evenly spaced x ticks on the EoS panels
for ax in axes[1, :]:
    if not ax.axison:          # skip panels left blank
        continue
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10))   # evenly spaced "nice" values
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.1f"))

# Save (before plt.show(), otherwise the figure may be cleared)
fig.savefig("eos_comparison.png", dpi=300, bbox_inches="tight")
fig.savefig("eos_comparison.pdf", bbox_inches="tight")

plt.show()