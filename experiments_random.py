"""Końcowy benchmark modeli na losowych mapach o różnych wymiarach.

Przykład szybkiego sprawdzenia:
    python experiments_random.py --quick

Pełny benchmark:
    python experiments_random.py --maps 30 --repeats 5 --min-size 15 --max-size 30
"""

import argparse
import csv
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import (
    baseline_greedy_vacuum, baseline_nearest, baseline_random, greedy_marginal,
)
from eval import evaluate, is_feasible, new_layout
from maps import make_random_instance
from simulated_annealing import simulated_annealing
from plot import plot_layout


def _write_csv(rows, path):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run_heuristic(name, method, inst):
    start = time.perf_counter()
    layout = method(inst)
    elapsed = time.perf_counter() - start
    if not is_feasible(inst, layout):
        raise RuntimeError(f"{name} zwrócił niepoprawny układ.")
    score = evaluate(inst, layout)[0]
    return {"method": name, "score": score, "time_s": elapsed,
            "status": "ok", "optimal": False}


def _run_instance(map_id, width, height, map_seed, args):
    inst = make_random_instance(width, height, seed=map_seed)
    empty_score = evaluate(inst, new_layout(inst))[0]
    base = {
        "map_id": map_id, "map_seed": map_seed, "width": width,
        "height": height, "free_cells": len(inst.cells),
        "variables": len(inst.cells) * inst.K, "budget": inst.budget,
        "empty_leak": empty_score,
    }
    rows = []
    layouts = {}

    # Random: najlepszy z ustalonej liczby prób; zapisujemy też średnią prób.
    start = time.perf_counter()
    random_layout, random_mean = baseline_random(
        inst, n=args.random_trials, seed=map_seed + 17_001
    )
    elapsed = time.perf_counter() - start
    random_score = evaluate(inst, random_layout)[0]
    layouts["random_best"] = random_layout
    rows.append({**base, "method": "random_best", "repeat": 0,
                 "score": random_score, "leak_pct": 100 * random_score / empty_score,
                 "time_s": elapsed, "random_trials": args.random_trials,
                 "random_trials_mean": random_mean, "status": "ok", "optimal": False})

    methods = [
        ("nearest", baseline_nearest),
        ("greedy_vacuum", baseline_greedy_vacuum),
        ("greedy_marginal", greedy_marginal),
    ]
    for name, method in methods:
        start = time.perf_counter()
        layout = method(inst)
        elapsed = time.perf_counter() - start
        if not is_feasible(inst, layout):
            raise RuntimeError(f"{name} zwrócił niepoprawny układ.")
        score = evaluate(inst, layout)[0]
        layouts[name] = layout
        rows.append({**base, "method": name, "score": score,
                     "time_s": elapsed, "status": "ok", "optimal": False,
                     "repeat": 0, "leak_pct": 100 * score / empty_score})

    # SA ma losowość wewnętrzną: kilka uruchomień na tej samej mapie.
    for repeat in range(args.repeats):
        sa_seed = int(np.random.SeedSequence([map_seed, repeat, 91_337]).generate_state(1)[0])
        start = time.perf_counter()
        layout, info = simulated_annealing(
            inst, seed=sa_seed,
            iterations_per_temp=args.sa_iterations,
        )
        elapsed = time.perf_counter() - start
        if not is_feasible(inst, layout):
            raise RuntimeError("SA zwróciło niepoprawny układ.")
        score = evaluate(inst, layout)[0]
        # Do wizualizacji zachowujemy najlepsze z pięciu uruchomień SA.
        if "simulated_annealing" not in layouts or score < evaluate(inst, layouts["simulated_annealing"])[0]:
            layouts["simulated_annealing"] = layout.copy()
        rows.append({**base, "method": "simulated_annealing", "repeat": repeat,
                     "seed": sa_seed, "score": score,
                     "leak_pct": 100 * score / empty_score,
                     "time_s": elapsed, "iterations": info["iterations"],
                     "status": "ok", "optimal": False})

    # MILP jest punktem odniesienia, nie głównym zawodnikiem. Ze względu na
    # gwałtowny wzrost czasu rozmiar modelu i limit czasu są ograniczone.
    if args.milp and len(inst.cells) * inst.K <= args.milp_max_variables:
        try:
            from milp import solve_milp
            import pulp
            start = time.perf_counter()
            layout, info = solve_milp(inst, time_limit=args.milp_time_limit)
            elapsed = time.perf_counter() - start
            has_solution = info.get("has_solution")
            if has_solution is None:
                has_solution = info.get("leak") is not None and (
                    info.get("status") in ("Optimal Solution Found", "Solution Found", "Integer Feasible")
                    or info.get("solver_status") == "Optimal"
                )
            if has_solution and is_feasible(inst, layout) and info.get("leak") is not None:
                score = evaluate(inst, layout)[0]
                layouts["MILP"] = layout.copy()
                solver_status = info.get("solver_status", "unknown")
                optimal = bool(info.get("optimal", (
                    solver_status == "Optimal" and
                    info.get("status") == "Optimal Solution Found"
                )))
                rows.append({**base, "method": "MILP", "repeat": 0,
                             "score": score, "leak_pct": 100 * score / empty_score,
                             "time_s": elapsed,
                             "status": info.get("status", "unknown"),
                             "solver_status": solver_status,
                             "optimal": optimal})
            else:
                rows.append({**base, "method": "MILP", "repeat": 0,
                             "score": "", "leak_pct": "", "time_s": elapsed,
                             "status": info.get("status", "no_feasible_solution"),
                             "solver_status": info.get("solver_status", "unknown"),
                             "optimal": False})
        except ImportError:
            rows.append({**base, "method": "MILP", "repeat": 0, "score": "",
                         "leak_pct": "", "time_s": "", "status": "PuLP unavailable",
                         "optimal": False})
        except Exception as error:
            rows.append({**base, "method": "MILP", "repeat": 0, "score": "",
                         "leak_pct": "", "time_s": "", "status": f"error: {error}",
                         "optimal": False})
    elif args.milp:
        rows.append({**base, "method": "MILP", "repeat": 0, "score": "",
                     "leak_pct": "", "time_s": "",
                     "status": f"skipped: {len(inst.cells) * inst.K} variables > limit",
                     "optimal": False})
    # Eksport układów dla tej instancji: plansze obok siebie + surowe macierze.
    if layouts:
        layout_dir = args.output_dir / "layouts"
        layout_dir.mkdir(parents=True, exist_ok=True)
        names = list(layouts)
        fig, axes = plt.subplots(1, len(names), figsize=(5 * len(names), 5.5), squeeze=False)
        for axis, name in zip(axes[0], names):
            plot_layout(inst, layouts[name], axis, name)
        fig.suptitle(f"Mapa {map_id} ({width}×{height}), seed={map_seed}")
        fig.tight_layout()
        fig.savefig(layout_dir / f"map_{map_id:02d}.png", dpi=140)
        plt.close(fig)
        np.savez_compressed(
            layout_dir / f"map_{map_id:02d}_layouts.npz",
            cells=np.asarray(inst.cells, dtype=int),
            **{name: np.asarray(layout, dtype=int) for name, layout in layouts.items()},
        )
    return rows


def _summarize(rows):
    summary = []
    methods = sorted({row["method"] for row in rows})
    for method in methods:
        valid = [row for row in rows if row["method"] == method
                 and isinstance(row.get("leak_pct"), (int, float))]
        if not valid:
            continue
        scores = np.asarray([row["leak_pct"] for row in valid], dtype=float)
        times = np.asarray([row["time_s"] for row in valid
                            if isinstance(row.get("time_s"), (int, float))], dtype=float)
        summary.append({
            "method": method, "runs": len(valid),
            "maps": len({row["map_id"] for row in valid}),
            "mean_leak_pct": float(scores.mean()),
            "std_leak_pct": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
            "median_leak_pct": float(np.median(scores)),
            "min_leak_pct": float(scores.min()),
            "max_leak_pct": float(scores.max()),
            "mean_time_s": float(times.mean()) if len(times) else "",
            "optimal_milp_runs": sum(bool(row.get("optimal")) for row in valid),
        })
    return sorted(summary, key=lambda row: row["mean_leak_pct"])


def _write_report(summary, rows, path, args):
    lines = [
        "# Raport benchmarku losowych map", "",
        f"- Liczba map: **{args.maps}**",
        f"- Zakres szerokości i wysokości: **{args.min_size}–{args.max_size}** pól (losowane niezależnie)",
        f"- Powtórzenia SA na mapę: **{args.repeats}**",
        f"- Losowy baseline: najlepszy z **{args.random_trials}** prób na mapę",
        f"- MILP: limit **{args.milp_time_limit}s**, maks. **{args.milp_max_variables}** zmiennych",
        "", "## Ranking (średni procent przecieku)", "",
        "Niższy wynik jest lepszy. Procent liczony jest względem przecieku tej samej mapy bez wież.",
        "", "| Miejsce | Model | Uruchomienia | Średnia ± odch. std. [%] | Mediana [%] | Średni czas [s] |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for index, item in enumerate(summary, 1):
        timing = f"{item['mean_time_s']:.3f}" if isinstance(item['mean_time_s'], (int, float)) else "—"
        lines.append(
            f"| {index} | {item['method']} | {item['runs']} | "
            f"{item['mean_leak_pct']:.2f} ± {item['std_leak_pct']:.2f} | "
            f"{item['median_leak_pct']:.2f} | {timing} |"
        )
    milp_rows = [r for r in rows if r["method"] == "MILP"]
    if milp_rows:
        lines += ["", "## MILP – statusy", ""]
        for row in milp_rows:
            lines.append(f"- Mapa {row['map_id']} ({row['width']}×{row['height']}): "
                         f"rozwiązanie: {row['status']}; status solvera: "
                         f"{row.get('solver_status', 'unknown')}; czas: {row['time_s']} s; "
                         f"optimum potwierdzone: {row['optimal']}.")
    lines += ["", "## Interpretacja", "",
              "Ranking porównuje jakość rozwiązań na wspólnych instancjach. Odchylenie standardowe obejmuje "
              "różnice między mapami, a dla SA także losowość kolejnych uruchomień. Czasy zależą od sprzętu "
              "i obciążenia systemu. Wynik MILP jest traktowany jako optimum wyłącznie wtedy, gdy solver "
              "potwierdził status Optimal; poprawne rozwiązanie znalezione po limicie czasu pozostaje "
              "wynikiem przybliżonym.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _plot(summary, out):
    if not summary:
        return
    names = [row["method"] for row in summary]
    means = [row["mean_leak_pct"] for row in summary]
    stds = [row["std_leak_pct"] for row in summary]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(names, means, yerr=stds, capsize=4)
    ax.set_ylabel("średni przeciek [% przecieku bez wież]")
    ax.set_title("Porównanie modeli na losowych mapach (mniej = lepiej)")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "random_benchmark_quality.png", dpi=150)
    plt.close(fig)

    timed = [row for row in summary if isinstance(row["mean_time_s"], (int, float))]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar([row["method"] for row in timed], [row["mean_time_s"] for row in timed])
    ax.set_ylabel("średni czas [s]")
    ax.set_title("Średni czas wykonania modelu")
    ax.tick_params(axis="x", rotation=20)
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "random_benchmark_time.png", dpi=150)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark wszystkich modeli na losowych mapach.")
    parser.add_argument("--maps", type=int, default=20, help="Liczba losowych map (domyślnie: 20).")
    parser.add_argument("--min-size", type=int, default=15, help="Minimalna szerokość/wysokość (domyślnie: 15).")
    parser.add_argument("--max-size", type=int, default=25, help="Maksymalna szerokość/wysokość (domyślnie: 25).")
    parser.add_argument("--repeats", type=int, default=5, help="Liczba uruchomień SA na mapę.")
    parser.add_argument("--random-trials", type=int, default=20, help="Liczba losowych układów na mapę.")
    parser.add_argument("--sa-iterations", type=int, default=100, help="Iteracje SA na temperaturę.")
    parser.add_argument("--seed", type=int, default=2026, help="Ziarno generatora map.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/random_benchmark"))
    parser.add_argument("--milp", action=argparse.BooleanOptionalAction, default=True,
                        help="Uwzględnij MILP (domyślnie tak; --no-milp wyłącza).")
    parser.add_argument("--milp-time-limit", type=int, default=300,
                        help="Limit czasu MILP na mapę w sekundach (domyślnie: 300).")
    parser.add_argument("--milp-max-variables", type=int, default=2000,
                        help="Pomiń MILP powyżej tej liczby zmiennych binarnych (domyślnie: 2000).")
    parser.add_argument("--quick", action="store_true", help="Mały test potoku: 3 mapy, 2 powtórzenia SA.")
    args = parser.parse_args()
    if args.quick:
        args.maps, args.repeats, args.random_trials = 3, 2, 5
        args.max_size = min(args.max_size, max(args.min_size, 16))
    if args.maps < 1 or args.repeats < 1 or args.random_trials < 1:
        parser.error("--maps, --repeats i --random-trials muszą być dodatnie.")
    if args.min_size < 5 or args.max_size < args.min_size:
        parser.error("Niepoprawny zakres wymiarów (minimum 5, max >= min).")
    return args


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    dimensions = rng.integers(args.min_size, args.max_size + 1, size=(args.maps, 2))
    seeds = rng.integers(0, 2**32 - 1, size=args.maps, dtype=np.uint32)
    all_rows = []
    start = time.perf_counter()
    for map_id, ((width, height), map_seed) in enumerate(zip(dimensions, seeds), 1):
        print(f"[{map_id}/{args.maps}] mapa {width}×{height}, seed={int(map_seed)}", flush=True)
        rows = _run_instance(map_id, int(width), int(height), int(map_seed), args)
        all_rows.extend(rows)
        for row in rows:
            if isinstance(row.get("score"), (int, float)):
                print(f"  {row['method']:20s} przeciek={row['score']:9.2f} "
                      f"({row['leak_pct']:6.2f}%) czas={row['time_s']:.3f}s "
                      f"{row.get('status', '')}")
            elif row["method"] == "MILP":
                print(f"  MILP                 {row['status']}")
    summary = _summarize(all_rows)
    _write_csv(all_rows, args.output_dir / "random_benchmark_runs.csv")
    _write_csv(summary, args.output_dir / "random_benchmark_summary.csv")
    _write_report(summary, all_rows, args.output_dir / "summary.md", args)
    _plot(summary, args.output_dir)


if __name__ == "__main__":
    main()
