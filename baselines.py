"""Proste heurystyki wykorzystywane jako punkty odniesienia."""

import numpy as np

from eval import evaluate, new_layout


def _spent_budget(inst, layout):
    """Oblicza łączny koszt wież na planszy."""
    return float((layout * inst.cost).sum())


def random_layout(inst, rng):
    """Buduje losowy układ, nie przekraczając budżetu."""
    layout = new_layout(inst)

    for _ in range(2000):
        cell_index = int(rng.integers(len(inst.cells)))
        tower_index = int(rng.integers(inst.K))
        cell_is_empty = layout[cell_index].sum() == 0
        tower_fits_budget = (
            _spent_budget(inst, layout) + inst.cost[tower_index] <= inst.budget
        )

        if cell_is_empty and tower_fits_budget:
            layout[cell_index, tower_index] = 1

    return layout


def baseline_random(inst, n=100, seed=0):
    """Zwraca najlepszy z n losowych układów oraz średni wynik."""
    rng = np.random.default_rng(seed)
    layouts = [random_layout(inst, rng) for _ in range(n)]
    scores = [evaluate(inst, layout)[0] for layout in layouts]
    best_index = int(np.argmin(scores))

    return layouts[best_index], float(np.mean(scores))


def baseline_nearest(inst):
    """Stawia najtańsze wieże zadające obrażenia najbliżej ścieżek."""
    cell_positions = np.array(inst.cells, dtype=float)
    path_positions = np.array(
        [position for path in inst.paths for position in path], dtype=float
    )

    # Dla każdego pola planszy obliczamy odległość do najbliższego pola ścieżki.
    distances = np.linalg.norm(
        cell_positions[:, None] - path_positions[None, :], axis=2
    ).min(axis=1)

    damage_towers = [k for k in range(inst.K) if not inst.is_slow[k]]
    cheapest_tower = min(damage_towers, key=lambda k: inst.cost[k])

    layout = new_layout(inst)
    for cell_index in np.argsort(distances):
        if _spent_budget(inst, layout) + inst.cost[cheapest_tower] > inst.budget:
            break
        layout[cell_index, cheapest_tower] = 1

    return layout


def baseline_greedy_vacuum(inst):
    """Greedy według wartości/kosztu bez uwzględniania nasycenia obrażeń."""
    layout = new_layout(inst)
    candidates = []

    # Wartość wieży to suma obrażeń na wszystkich falach i odcinkach,
    # pomnożona przez wagę danej fali. Nie uwzględniamy tu innych wież.
    for cell_index in range(len(inst.cells)):
        for tower_index in range(inst.K):
            if inst.is_slow[tower_index]:
                continue
            value = float(
                (inst.A[cell_index, tower_index] * inst.w[:, None]).sum()
            )
            value_per_cost = value / inst.cost[tower_index]
            candidates.append((value_per_cost, cell_index, tower_index))

    # Najpierw rozpatrujemy wieże o największej wartości przypadającej na koszt.
    candidates.sort(reverse=True)

    for value_per_cost, cell_index, tower_index in candidates:
        if value_per_cost <= 0:
            break
        if layout[cell_index].sum() > 0:
            continue
        if _spent_budget(inst, layout) + inst.cost[tower_index] > inst.budget:
            continue
        layout[cell_index, tower_index] = 1

    return layout


def greedy_marginal(inst):
    """Dodaje wieżę dającą największą poprawę wyniku w przeliczeniu na koszt."""
    layout = new_layout(inst)
    current_score = evaluate(inst, layout)[0]

    while True:
        best_choice = None
        best_gain_per_cost = 1e-9
        remaining_budget = inst.budget - _spent_budget(inst, layout)
        empty_cells = np.flatnonzero(layout.sum(axis=1) == 0)

        for cell_index in empty_cells:
            for tower_index in range(inst.K):
                tower_cost = inst.cost[tower_index]
                if tower_cost > remaining_budget:
                    continue

                # Tymczasowo dodajemy wieżę, mierzymy zmianę wyniku i ją usuwamy.
                layout[cell_index, tower_index] = 1
                new_score = evaluate(inst, layout)[0]
                gain_per_cost = (current_score - new_score) / tower_cost
                layout[cell_index, tower_index] = 0

                if gain_per_cost > best_gain_per_cost:
                    best_choice = (cell_index, tower_index)
                    best_gain_per_cost = gain_per_cost

        # Kończymy, jeśli żadna kolejna wieża nie poprawia wyniku.
        if best_choice is None:
            return layout

        cell_index, tower_index = best_choice
        layout[cell_index, tower_index] = 1
        current_score = evaluate(inst, layout)[0]
