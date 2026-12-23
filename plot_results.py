"""Draw the learning curves:  python plot_results.py [folder with jobs0.json ... force2.json]   (default: results, our own runs)"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

folder = Path(sys.argv[1] if len(sys.argv) > 1 else "results")
BG, INK, SOFT, GRID = "#0b1020", "#eef2fb", "#9aa6c0", "#1d2740"
ARMS = {"base": ("head start", "#c98500"), "zero": ("from zero", "#3987e5")}

flows = [json.loads(p.read_text()) for p in sorted(folder.glob("jobs?.json"))]
orbits = [json.loads(p.read_text()) for p in sorted(folder.glob("force?.json"))]


def curve(runs, key, arm, job=None):
    """-> numbers of examples, and one row of errors per run"""
    rows = [[r for r in run if r["arm"] == arm and r.get("job") == job] for run in runs]
    return [r["n"] for r in rows[0]], np.array([[r[key] for r in row] for row in rows])


panels = [
    ("Flows: how thick is the fluid?", "average miss (log scale of thickness)", flows, "test", "thick", 1),
    ("Flows: draw the next half second", "error, % of the answer", flows, "test", "next", 100),
    ("Orbits: how strong is the star's pull?", "typical miss, %", orbits, "miss", None, 100),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.6), facecolor=BG)
fig.subplots_adjust(left=0.055, right=0.985, top=0.78, bottom=0.15, wspace=0.24)
for ax, (title, ylabel, runs, key, job, scale) in zip(axes, panels):
    ax.set_facecolor(BG)
    for arm, (name, color) in ARMS.items():
        n, e = curve(runs, key, arm, job)
        ax.plot(n, scale * e.mean(0), color=color, lw=2, label=name, zorder=3)
        for row in e:
            ax.scatter(n, scale * row, s=26, color=color, alpha=0.75, edgecolors=BG, linewidths=0.8, zorder=4)
    ax.set_xscale("log")
    ax.set_xticks(n, [f"{k:,}" for k in n])
    ax.minorticks_off()
    ax.set_ylim(0)
    ax.set_title(title, color=INK, fontsize=12.5, loc="left", pad=10)
    ax.set_xlabel("examples of the new job", color=SOFT, fontsize=10)
    ax.set_ylabel(ylabel, color=SOFT, fontsize=10)
    ax.tick_params(colors=SOFT, length=0, labelsize=10)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.spines[:].set_visible(False)
handles, names = axes[0].get_legend_handles_labels()
fig.legend(handles, names, loc="upper left", bbox_to_anchor=(0.045, 0.99), ncol=2, frameon=False, labelcolor=INK, fontsize=12)
fig.text(0.985, 0.935, f"lower is better · dots: {len(flows)} separate runs · lines: their average", color=SOFT, fontsize=10.5, ha="right")
out = folder / "result.png"
fig.savefig(out, dpi=130, facecolor=BG)
print("Saved", out)
