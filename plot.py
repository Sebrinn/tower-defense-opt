"""Funkcje tworzące wykresy i wizualizacje rozmieszczenia wież."""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


TOWER_COLORS = [
    "tab:blue",
    "tab:green",
    "tab:red",
    "tab:purple",
    "tab:orange",
]


def plot_layout(inst, layout, ax=None, title=""):
    """Rysuje ścieżki przeciwników i wieże na planszy."""
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 6))

    ax.set_xlim(-0.5, inst.width - 0.5)
    ax.set_ylim(-0.5, inst.height - 0.5)
    ax.set_aspect("equal")
    ax.set_title(title)

    # Ścieżki rysujemy przed wieżami, aby wieże były widoczne na wierzchu.
    for path_index, path in enumerate(inst.paths):
        x_positions, y_positions = zip(*path)
        ax.plot(
            x_positions,
            y_positions,
            "-",
            linewidth=6,
            color="lightgray",
            zorder=1,
        )
        ax.annotate(f"wejście {path_index}", path[0], fontsize=7)

    # Okręgi oznaczają wieże zadające obrażenia, kwadraty – spowalniacze.
    placed_towers = zip(*np.nonzero(layout))
    for cell_index, tower_index in placed_towers:
        x_position, y_position = inst.cells[cell_index]
        marker = "s" if inst.is_slow[tower_index] else "o"
        ax.scatter(
            x_position,
            y_position,
            s=70,
            color=TOWER_COLORS[tower_index],
            marker=marker,
            zorder=3,
        )

    # Puste punkty służą wyłącznie do utworzenia legendy.
    for tower_index, tower in enumerate(inst.towers):
        ax.scatter(
            [],
            [],
            color=TOWER_COLORS[tower_index],
            label=tower.name,
        )

    ax.legend(fontsize=7, loc="upper right")
    return ax


def plot_comparison(results, filename="baselines.png"):
    """Rysuje porównanie ważonego przecieku dla wszystkich metod."""
    names = list(results.keys())
    scores = list(results.values())

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.bar(names, scores, color="steelblue")
    axis.set_ylabel("ważony przeciek HP (mniej = lepiej)")
    axis.tick_params(axis="x", labelrotation=20)
    figure.tight_layout()
    figure.savefig(filename, dpi=130)
    plt.close(figure)


def plot_fluid_vs_sim(fluid_results, simulation_results, filename="sim_vs_fluid.png"):
    """Porównuje model płynowy z symulacją pojedynczych przeciwników."""
    names = list(fluid_results.keys())
    positions = np.arange(len(names))
    bar_width = 0.38

    fluid_scores = [fluid_results[name] for name in names]
    simulation_scores = [simulation_results[name] for name in names]

    figure, axis = plt.subplots(figsize=(7.5, 3.6))
    fluid_bars = axis.bar(
        positions - bar_width / 2,
        fluid_scores,
        bar_width,
        color="#9AA9BF",
        label="model płynowy (evaluate)",
    )
    simulation_bars = axis.bar(
        positions + bar_width / 2,
        simulation_scores,
        bar_width,
        color="#2F5D8A",
        label="symulacja pojedynczych wrogów",
    )

    axis.bar_label(fluid_bars, fmt="%.0f", fontsize=8)
    axis.bar_label(simulation_bars, fmt="%.0f", fontsize=8)
    axis.set_xticks(positions, [name.replace(" ", "\n", 1) for name in names])
    axis.set_ylabel("ważony przeciek HP\n(mniej = lepiej)", fontsize=9)
    axis.set_ylim(0, max(fluid_scores) * 1.15)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(fontsize=8, frameon=False)

    figure.tight_layout()
    figure.savefig(filename, dpi=200)
    plt.close(figure)
