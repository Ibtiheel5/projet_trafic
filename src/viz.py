"""Style graphique commun (matplotlib) : marques fines, axes discrets,
palette catégorielle à ordre fixe validée pour le daltonisme."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FIG_DIR

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
SEQ = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
# Niveaux de congestion = états -> palette de statut (toujours avec libellé)
LEVEL_COLORS = ["#0aac23", "#fbb315", "#f18a59", "#dc3c3d"]
INK, INK2, GRID = "#191919", "#666666", "#e7e7e7"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    "lines.linewidth": 2, "legend.frameon": False, "text.color": INK,
})


def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path)
    plt.close(fig)
    print("  Figure générée :", path)
    return path
