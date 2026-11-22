import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COL = ["tab:blue", "tab:green", "tab:red", "tab:purple", "tab:orange"]


def plot_layout(inst, x, ax=None, title=""):
    ax = ax or plt.subplots(figsize=(6, 6))[1]
    ax.set_xlim(-.5, inst.size - .5); ax.set_ylim(-.5, inst.size - .5)
    ax.set_aspect("equal"); ax.set_title(title)
    for i, p in enumerate(inst.paths):
        xs, ys = zip(*p)
        ax.plot(xs, ys, "-", lw=6, color="lightgray", zorder=1)
        ax.annotate(f"wejście {i}", p[0], fontsize=7)
    for c, k in zip(*np.nonzero(x)):
        cx, cy = inst.cells[c]
        ax.scatter(cx, cy, s=70, color=COL[k], zorder=3,
                   marker="s" if inst.is_slow[k] else "o")
    for k, t in enumerate(inst.towers):
        ax.scatter([], [], color=COL[k], label=t.name)
    ax.legend(fontsize=7, loc="upper right")
    return ax


def plot_comparison(results, fname="baselines.png"):
    names, vals = zip(*results.items())
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(names, vals, color="steelblue")
    ax.set_ylabel("ważony przeciek HP (mniej = lepiej)")
    plt.xticks(rotation=20); plt.tight_layout(); fig.savefig(fname, dpi=130)


def plot_fluid_vs_sim(fluid, sim, fname="sim_vs_fluid.png"):
    """NOWE (etap 2): przeciek tych samych układów w modelu płynowym i w symulacji.
    fluid, sim: słowniki {nazwa układu: ważony przeciek} o tych samych kluczach."""
    names = list(fluid)
    i = np.arange(len(names)); w = 0.38
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    b1 = ax.bar(i - w / 2, [fluid[n] for n in names], w, color="#9AA9BF",
                label="model płynowy (evaluate)")
    b2 = ax.bar(i + w / 2, [sim[n] for n in names], w, color="#2F5D8A",
                label="symulacja pojedynczych wrogów")
    ax.bar_label(b1, fmt="%.0f", fontsize=8); ax.bar_label(b2, fmt="%.0f", fontsize=8)
    ax.set_xticks(i, [n.replace(" ", "\n", 1) for n in names], fontsize=9)
    ax.set_ylabel("ważony przeciek HP\n(mniej = lepiej)", fontsize=9)
    ax.set_ylim(0, max(fluid.values()) * 1.15)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    plt.tight_layout(); fig.savefig(fname, dpi=200)
