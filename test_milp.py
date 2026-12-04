"""(MILP): test modelu MILP na małym budżecie."""
import pytest

pytest.importorskip("pulp")

from maps import default_instance
from eval import evaluate, is_feasible
from baselines import greedy_marginal
from milp import solve_milp

inst = default_instance(budget=20)
x, info = solve_milp(inst, time_limit=60)
print(info)
assert info["status"] == "Optimal Solution Found"
assert is_feasible(inst, x)
# cel MILP == evaluate() dla tego samego układu (model zgodny z funkcją oceny)
assert abs(evaluate(inst, x)[0] - info["leak"]) < 1e-3
# optimum nie może być gorsze od heurystyki
g = evaluate(inst, greedy_marginal(inst))[0]
print("MILP:", round(info["leak"], 1), "| greedy krańcowy:", round(g, 1))
assert info["leak"] <= g + 1e-6
print("OK")
