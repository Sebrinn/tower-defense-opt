import time
import numpy as np
import pulp


def solve_milp(inst, time_limit=300, eps=1e-6, msg=False, log_path=None):
    C, K, F, P = len(inst.cells), inst.K, inst.F, inst.P
    m = pulp.LpProblem("tower_defense", pulp.LpMinimize)

    # zmienne x tylko tam, gdzie wieża cokolwiek zasięga (reszta i tak = 0)
    useful = [(c, k) for c in range(C) for k in range(K) if inst.cov[c, k].any()]
    x = {ck: pulp.LpVariable(f"x_{ck[0]}_{ck[1]}", cat="Binary") for ck in useful}
    by_cell = {}
    for c, k in useful:
        by_cell.setdefault(c, []).append(x[c, k])

    m += pulp.lpSum(inst.cost[k] * v for (c, k), v in x.items()) <= inst.budget       # (1)
    for vs in by_cell.values():
        if len(vs) > 1:
            m += pulp.lpSum(vs) <= 1                                                    # (2)

    leak_terms, early_terms = [], []
    for f in range(F):
        Pf = len(inst.paths[inst.waves[f].path])
        r = [pulp.LpVariable(f"r_{f}_{p}", lowBound=0) for p in range(Pf + 1)]
        m += r[0] == inst.H[f]                                                          # (3)
        for p in range(Pf):
            raw = pulp.lpSum(inst.A[c, k, f, p] * v for (c, k), v in x.items()
                             if inst.A[c, k, f, p] > 0)
            slow = [v for (c, k), v in x.items() if inst.is_slow[k] and inst.cov[c, k, f, p]]
            z = pulp.LpVariable(f"z_{f}_{p}", lowBound=0)
            if slow and inst.sigma > 0:
                u = pulp.LpVariable(f"u_{f}_{p}", cat="Binary")
                b = pulp.LpVariable(f"b_{f}_{p}", lowBound=0)
                m += u <= pulp.lpSum(slow)
                m += b <= raw
                m += b <= inst.H[f] * u
                m += z <= raw + inst.sigma * b                                          # (5)
            else:
                m += z <= raw                                                           # (5)
            m += z <= r[p]                                                              # (6)
            m += r[p + 1] == r[p] - z                                                   # (4)
        leak_terms.append(inst.w[f] * r[Pf])
        early_terms += r[:Pf]
    m += pulp.lpSum(leak_terms) + eps * pulp.lpSum(early_terms)

    t = time.time()
    m.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, logPath=log_path))
    dt = time.time() - t

    xs = np.zeros((C, K), dtype=int)
    for (c, k), v in x.items():
        if v.value() is not None and v.value() > 0.5:
            xs[c, k] = 1
    # uwaga: m.status bywa "Optimal" także po przerwaniu na limicie -- stąd sol_status
    info = {"status": pulp.LpSolution[m.sol_status], "time": dt,
            "leak": float(pulp.value(pulp.lpSum(leak_terms))),
            "n_bin": len(x) + sum(1 for v in m.variables() if v.name.startswith("u_"))}
    return xs, info
