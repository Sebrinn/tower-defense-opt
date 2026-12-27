"""Uruchamia wszystkie metody porównawcze i zapisuje wykresy.

Podstawowe użycie:
    python run_baselines.py

Przykłady:
    python run_baselines.py --seed 123
    python run_baselines.py --output-dir wyniki/test --milp-time-limit 60
"""

import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from baselines import (
    baseline_greedy_vacuum,
    baseline_nearest,
    baseline_random,
    greedy_marginal,
)
from eval import evaluate, is_feasible, new_layout
from maps import default_instance
from plot import plot_comparison, plot_fluid_vs_sim, plot_layout
from simulate import simulate
from simulated_annealing import simulated_annealing


def parse_arguments():
    """Odczytuje opcje uruchomienia programu."""
    parser = argparse.ArgumentParser(
        description="Porównuje heurystyki rozmieszczania wież i model MILP."
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Ziarno losowości dla losowania i symulowanego wyżarzania (domyślnie: 42).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Katalog na wygenerowane wykresy (domyślnie: results).",
    )
    parser.add_argument(
        "--milp-time-limit",
        type=int,
        default=30,
        help="Limit czasu MILP w sekundach (domyślnie: 30).",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    instance = default_instance(budget=100)
    print(
        f"Pola: {len(instance.cells)}, wieże: {instance.K}, "
        f"fale: {instance.F}, HP fal: {instance.H}, budżet: {instance.budget}"
    )
    print(f"Przeciek bez wież: {evaluate(instance, new_layout(instance))[0]:.1f}\n")

    results = {}
    layouts = {}

    # Losowy baseline: raportujemy średni wynik, a wizualizujemy najlepszy układ.
    random_layout, random_mean = baseline_random(instance, seed=args.seed)
    results["losowy (średnia)"] = random_mean
    layouts["losowy (najlepszy)"] = random_layout
    print(f"{'losowy (średnia)':22s} przeciek={random_mean:8.1f}")

    heuristic_methods = [
        ("najbliżej ścieżki", baseline_nearest),
        ("greedy w próżni", baseline_greedy_vacuum),
        ("greedy krańcowy", greedy_marginal),
    ]

    for name, method in heuristic_methods:
        start_time = time.perf_counter()
        layout = method(instance)
        elapsed_time = time.perf_counter() - start_time
        score, leak_per_wave = evaluate(instance, layout)

        if not is_feasible(instance, layout):
            raise RuntimeError(f"Algorytm {name} zwrócił niepoprawny układ.")

        results[name] = score
        layouts[name] = layout
        print(
            f"{name:22s} przeciek={score:8.1f}  czas={elapsed_time:.2f}s  "
            f"per fala={leak_per_wave.round(0)}"
        )

    # Nowa heurystyka: symulowane wyżarzanie.
    annealing_layout, annealing_info = simulated_annealing(
        instance, seed=args.seed
    )
    annealing_score, annealing_leak = evaluate(instance, annealing_layout)
    if not is_feasible(instance, annealing_layout):
        raise RuntimeError("Symulowane wyżarzanie zwróciło niepoprawny układ.")

    results["symulowane wyżarzanie"] = annealing_score
    layouts["symulowane wyżarzanie"] = annealing_layout
    print(
        f"{'symulowane wyżarzanie':22s} przeciek={annealing_score:8.1f}  "
        f"czas={annealing_info['time']:.2f}s  "
        f"iteracje={annealing_info['iterations']}  "
        f"per fala={annealing_leak.round(0)}"
    )

    # MILP wymaga PuLP. Jeśli biblioteki nie ma, pozostałe metody nadal działają.
    try:
        import pulp
        from milp import solve_milp
    except ImportError as error:
        print(f"\nPominięto MILP: nie można zaimportować PuLP ({error}).")
    else:
        try:
            milp_layout, milp_info = solve_milp(
                instance, time_limit=args.milp_time_limit
            )
        except pulp.PulpSolverError as error:
            print(f"\nPominięto MILP: solver nie mógł rozwiązać modelu ({error}).")
        else:
            if is_feasible(instance, milp_layout) and milp_info.get("leak") is not None:
                milp_score, milp_leak = evaluate(instance, milp_layout)
                results["MILP"] = milp_score
                layouts["MILP"] = milp_layout
                print(
                    f"{'MILP':22s} przeciek={milp_score:8.1f}  "
                    f"czas={milp_info['time']:.2f}s  per fala={milp_leak.round(0)}  "
                    f"[{milp_info['status']}]"
                )
            else:
                print(
                    "\nPominięto wynik MILP: solver nie zwrócił poprawnego "
                    f"rozmieszczenia (status: {milp_info['status']})."
                )

    # Porównanie modelu płynowego z symulacją pojedynczych przeciwników.
    print("\n--- Model płynowy a symulacja pojedynczych przeciwników ---")
    fluid_results = {}
    simulation_results = {}

    for name, layout in layouts.items():
        simulation_score, _, killed, unit_counts = simulate(
            instance, layout, seed=args.seed
        )
        fluid_results[name] = evaluate(instance, layout)[0]
        simulation_results[name] = simulation_score
        print(
            f"{name:22s} model={fluid_results[name]:8.1f}  "
            f"symulacja={simulation_score:8.1f}  "
            f"zabici={killed.sum()}/{unit_counts.sum()} per fala={killed}"
        )

    # Wszystkie pliki wynikowe trafiają do jednego katalogu.
    plot_comparison(
        results, filename=str(args.output_dir / "baselines.png")
    )
    plot_fluid_vs_sim(
        fluid_results,
        simulation_results,
        filename=str(args.output_dir / "sim_vs_fluid.png"),
    )

    layout_names = [
        name
        for name in [
            "greedy w próżni",
            "greedy krańcowy",
            "symulowane wyżarzanie",
            "MILP",
        ]
        if name in layouts
    ]
    figure, axes = plt.subplots(
        1, len(layout_names), figsize=(5 * len(layout_names), 5.5)
    )
    axes = list(axes) if hasattr(axes, "__len__") else [axes]

    for axis, name in zip(axes, layout_names):
        plot_layout(instance, layouts[name], axis, name)

    figure.tight_layout()
    figure.savefig(args.output_dir / "layouts.png", dpi=120)
    plt.close(figure)

    print(f"\nZapisano wykresy w katalogu: {args.output_dir.resolve()}")
    print("- baselines.png")
    print("- sim_vs_fluid.png")
    print("- layouts.png")


if __name__ == "__main__":
    main()
