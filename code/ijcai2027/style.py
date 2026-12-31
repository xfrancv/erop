"""Shared matplotlib style for the IJCAI-27 figures (no usetex, Type-42 fonts)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# colour-blind-safe palette; one fixed colour per selector across all figures
COL = {"E": "#0077BB", "T": "#EE7733", "A": "#009988", "MI": "#CC3311",
       "BR": "#EE3377", "E01": "#33BBEE", "MAP": "#777777", "COUNT": "#AA8800",
       "RANDOM": "#BBBBBB", "TRAIN": "#555555"}
NAME = {"E": "Epistemic $E_*$", "T": "Total $T_*$ (Bayesian)", "A": "Aleatoric $A_*$",
        "MI": "Mutual information", "BR": "Brier epistemic", "E01": "0/1 epistemic",
        "MAP": "MAP plug-in", "COUNT": "Count", "RANDOM": "Random"}


def setup():
    plt.rcParams.update({
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5,
        "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "axes.linewidth": 0.5, "lines.linewidth": 1.3,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "legend.frameon": False, "figure.dpi": 150,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt
