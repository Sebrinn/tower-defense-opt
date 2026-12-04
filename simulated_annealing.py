"""Symulowane wyżarzanie do szukania rozmieszczenia wież.

Algorytm korzysta z tej samej funkcji oceny co pozostałe heurystyki:
ważony przeciek punktów życia przeciwników. Mniejszy wynik jest lepszy.
"""

import math
import time

import numpy as np

from eval import evaluate, is_feasible, new_layout


def _spent_budget(inst, layout):
    """Zwraca koszt wież umieszczonych na planszy."""
    return float((layout * inst.cost).sum())


def _random_layout(inst, rng):
    """Tworzy losowy, ale poprawny układ początkowy."""
    layout = new_layout(inst)
    cells = rng.permutation(len(inst.cells))

    for cell_index in cells:
        tower_types = rng.permutation(inst.K)
        for tower_index in tower_types:
            tower_cost = inst.cost[tower_index]
            if _spent_budget(inst, layout) + tower_cost <= inst.budget:
                # Na tym polu stawiamy najwyżej jedną wieżę.
                layout[cell_index, tower_index] = 1
                break

    return layout


def _make_neighbor(inst, layout, rng, max_attempts=40):
    """Tworzy sąsiedni układ przez dodanie, usunięcie, zmianę lub ruch wieży.

    Jeżeli wylosowana operacja nie jest możliwa (np. brak wolnych pól),
    próbujemy ponownie. Zwracamy None, gdy nie uda się wykonać poprawnej zmiany.
    """
    current_cost = _spent_budget(inst, layout)

    for _ in range(max_attempts):
        neighbor = layout.copy()
        placed_cells = np.flatnonzero(layout.sum(axis=1))
        empty_cells = np.flatnonzero(layout.sum(axis=1) == 0)
        operation = rng.choice(["add", "remove", "change", "move"])

        if operation == "add" and len(empty_cells):
            cell_index = int(rng.choice(empty_cells))
            affordable = [k for k in range(inst.K)
                          if current_cost + inst.cost[k] <= inst.budget]
            if affordable:
                tower_index = int(rng.choice(affordable))
                neighbor[cell_index, tower_index] = 1
                return neighbor

        elif operation == "remove" and len(placed_cells):
            cell_index = int(rng.choice(placed_cells))
            tower_index = int(np.flatnonzero(layout[cell_index])[0])
            neighbor[cell_index, tower_index] = 0
            return neighbor

        elif operation == "change" and len(placed_cells):
            cell_index = int(rng.choice(placed_cells))
            old_tower = int(np.flatnonzero(layout[cell_index])[0])
            neighbor[cell_index, old_tower] = 0
            affordable = [k for k in range(inst.K) if k != old_tower
                          and current_cost - inst.cost[old_tower] + inst.cost[k]
                          <= inst.budget]
            if affordable:
                new_tower = int(rng.choice(affordable))
                neighbor[cell_index, new_tower] = 1
                return neighbor

        elif operation == "move" and len(placed_cells) and len(empty_cells):
            old_cell = int(rng.choice(placed_cells))
            new_cell = int(rng.choice(empty_cells))
            tower_index = int(np.flatnonzero(layout[old_cell])[0])
            neighbor[old_cell, tower_index] = 0
            neighbor[new_cell, tower_index] = 1
            return neighbor

    return None


def _estimate_initial_temperature(inst, layout, current_score, rng):
    """Dobiera temperaturę tak, by typowy gorszy ruch miał 80% szans akceptacji."""
    worsening_differences = []

    for _ in range(100):
        neighbor = _make_neighbor(inst, layout, rng)
        if neighbor is None:
            continue
        difference = evaluate(inst, neighbor)[0] - current_score
        if difference > 0:
            worsening_differences.append(difference)

    if not worsening_differences:
        return 1.0

    typical_increase = float(np.median(worsening_differences))
    return max(typical_increase / -math.log(0.8), 1e-9)


def simulated_annealing(
    inst,
    initial_temp=None,
    cooling_rate=0.95,
    min_temp_ratio=0.001,
    iterations_per_temp=100,
    seed=0,
):
    """Szuka dobrego rozmieszczenia wież metodą symulowanego wyżarzania.

    Parametry:
        initial_temp: temperatura początkowa; None oznacza automatyczny dobór.
        cooling_rate: mnożnik temperatury po każdej serii iteracji (0, 1).
        min_temp_ratio: koniec działania po osiągnięciu tej części temperatury startowej.
        iterations_per_temp: liczba prób dla jednej temperatury.
        seed: ziarno generatora losowego.

    Zwraca:
        (layout, info), gdzie layout jest najlepszym znalezionym układem,
        a info zawiera podstawowe statystyki działania algorytmu.
    """
    if not 0 < cooling_rate < 1:
        raise ValueError("cooling_rate musi należeć do przedziału (0, 1).")
    if not 0 < min_temp_ratio < 1:
        raise ValueError("min_temp_ratio musi należeć do przedziału (0, 1).")
    if iterations_per_temp < 1:
        raise ValueError("iterations_per_temp musi być dodatnie.")
    if initial_temp is not None and initial_temp <= 0:
        raise ValueError("initial_temp musi być dodatnie.")

    start_time = time.perf_counter()
    rng = np.random.default_rng(seed)

    current_layout = _random_layout(inst, rng)
    current_score = evaluate(inst, current_layout)[0]
    initial_score = current_score
    best_layout = current_layout.copy()
    best_score = current_score

    if initial_temp is None:
        temperature = _estimate_initial_temperature(
            inst, current_layout, current_score, rng
        )
    else:
        temperature = float(initial_temp)

    start_temperature = temperature
    stop_temperature = start_temperature * min_temp_ratio
    iterations = 0
    accepted_moves = 0

    while temperature > stop_temperature:
        for _ in range(iterations_per_temp):
            iterations += 1
            neighbor = _make_neighbor(inst, current_layout, rng)
            if neighbor is None:
                continue

            neighbor_score = evaluate(inst, neighbor)[0]
            score_difference = neighbor_score - current_score

            # Lepsze ruchy przyjmujemy zawsze. Gorsze czasami akceptujemy,
            # aby algorytm mógł wyjść z lokalnego optimum.
            if score_difference <= 0 or rng.random() < math.exp(
                -score_difference / temperature
            ):
                current_layout = neighbor
                current_score = neighbor_score
                accepted_moves += 1

                if current_score < best_score:
                    best_layout = current_layout.copy()
                    best_score = current_score

        temperature *= cooling_rate

    elapsed_time = time.perf_counter() - start_time

    # Kontrola poprawności rozwiązania przed zwróceniem go do programu głównego.
    if not is_feasible(inst, best_layout):
        raise RuntimeError("Symulowane wyżarzanie zwróciło niepoprawny układ.")

    info = {
        "initial_score": float(initial_score),
        "best_score": float(best_score),
        "time": elapsed_time,
        "iterations": iterations,
        "accepted_moves": accepted_moves,
        "initial_temp": float(start_temperature),
    }
    return best_layout, info
