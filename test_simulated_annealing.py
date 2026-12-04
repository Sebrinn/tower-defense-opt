"""Testy heurystyki symulowanego wyżarzania."""

import numpy as np

from eval import evaluate, is_feasible
from maps import default_instance
from simulated_annealing import simulated_annealing


def test_simulated_annealing_returns_feasible_layout():
    instance = default_instance(budget=100)
    layout, info = simulated_annealing(
        instance,
        iterations_per_temp=20,
        seed=123,
    )

    assert is_feasible(instance, layout)
    assert np.all((layout == 0) | (layout == 1))
    assert info["iterations"] > 0
    assert np.isclose(evaluate(instance, layout)[0], info["best_score"])
    assert info["best_score"] <= info["initial_score"]


def test_simulated_annealing_is_reproducible():
    instance = default_instance(budget=100)

    first_layout, first_info = simulated_annealing(
        instance, iterations_per_temp=20, seed=42
    )
    second_layout, second_info = simulated_annealing(
        instance, iterations_per_temp=20, seed=42
    )

    assert np.array_equal(first_layout, second_layout)
    assert first_info["best_score"] == second_info["best_score"]
