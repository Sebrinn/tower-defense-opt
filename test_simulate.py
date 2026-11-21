"""NOWE (etap 2): testy symulatora z pojedynczymi przeciwnikami."""
import numpy as np
from maps import default_instance
from eval import new_layout
from simulate import simulate, spawn_units
from baselines import greedy_marginal

inst = default_instance(budget=100)

# 1) fala rozbita na właściwą liczbę wrogów i suma HP zgadza się z H
u = spawn_units(inst)
assert len(u.hp) == sum(w.n for w in inst.waves)
assert np.allclose([u.hp0[u.wave == f].sum() for f in range(inst.F)], inst.H)

# 2) bez wież nikt nie ginie, cały HP przecieka
total, leak, killed, n = simulate(inst, new_layout(inst))
assert np.allclose(leak, inst.H) and killed.sum() == 0

# 3) z wieżami przeciek maleje i ktoś ginie
total2, leak2, killed2, _ = simulate(inst, greedy_marginal(inst))
print("zabici per fala:", killed2, "/", n, "| przeciek:", leak2.round(0))
assert total2 < total and killed2.sum() > 0
print("OK")
