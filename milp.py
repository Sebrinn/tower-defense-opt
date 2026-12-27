import time
import numpy as np
import pulp


def solve_milp(inst, time_limit=60, msg=False, log_path=None):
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

    leak_terms = []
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
    m += pulp.lpSum(leak_terms)

    t = time.time()
    m.solve(pulp.PULP_CBC_CMD(msg=msg, timeLimit=time_limit, logPath=log_path))
    dt = time.time() - t

    solution_status = pulp.LpSolution.get(m.sol_status, str(m.sol_status))
    solver_status = pulp.LpStatus.get(m.status, str(m.status))

    # PuLP przechowuje osobno status modelu i status znalezionego rozwiązania.
    # Sam status modelu "Optimal" nie wystarcza do potwierdzenia optimum.
    has_solution = m.sol_status in (
        pulp.LpSolutionOptimal,
        pulp.LpSolutionIntegerFeasible,
    )
    optimal = (
        m.status == pulp.LpStatusOptimal
        and m.sol_status == pulp.LpSolutionOptimal
    )

    xs = np.zeros((C, K), dtype=int)
    if has_solution:
        for (c, k), v in x.items():
            if v.value() is not None and v.value() > 0.5:
                xs[c, k] = 1

    objective_value = pulp.value(pulp.lpSum(leak_terms)) if has_solution else None
    info = {
        "status": solution_status,
        "solver_status": solver_status,
        "has_solution": has_solution,
        "optimal": optimal,
        "time": dt,
        "leak": float(objective_value) if objective_value is not None else None,
        "n_bin": len(x) + sum(
            1 for v in m.variables() if v.name.startswith("u_")
        ),
    }
    return xs, info
