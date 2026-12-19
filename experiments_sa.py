import argparse
import csv
import os
import time
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from baselines import greedy_marginal
from eval import evaluate, is_feasible, new_layout
from maps import make_instance
from simulated_annealing import simulated_annealing

# Kolory zgodne z paletą kategoryczną (stała kolejność: SA, greedy).
COLOR_SA = "#257de0"
COLOR_GREEDY = "#f47230"
COLOR_TEXT = "#666666"
COLOR_GRID = "#e5e5e5"

DEFAULT_SA = {"cooling_rate": 0.95, "iterations_per_temp": 100,
              "min_temp_ratio": 0.001}

PARAM_GRID = {
    "cooling_rate": [0.8, 0.9, 0.95, 0.98],
    "iterations_per_temp": [25, 50, 100, 200],
    "min_temp_ratio": [1e-1, 1e-2, 1e-3, 1e-4],
}

# Grupy instancji do serii "scaling": (etykieta, parametry make_instance).
SCALING_GROUPS = {
    "rozmiar mapy": [
        ("20×20, B=100", {"size": 20, "budget": 100}),
        ("30×30, B=150", {"size": 30, "budget": 150}),
        ("40×40, B=200", {"size": 40, "budget": 200}),
    ],
    "budżet": [
        ("B=50", {"budget": 50}),
        ("B=100", {"budget": 100}),
        ("B=150", {"budget": 150}),
        ("B=200", {"budget": 200}),
    ],
    "fale i wieże": [
        ("bazowa", {}),
        ("fale ×2", {"wave_scale": 2.0}),
        ("HP ×1.5", {"hp_scale": 1.5}),
        ("zasięg ×0.75", {"tower_range_scale": 0.75}),
        ("koszt ×0.75", {"tower_cost_scale": 0.75}),
    ],
}


# ---------------------------------------------------------------------------
# Zadania wykonywane w procesach roboczych
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _instance(key):
    """Buduje (i zapamiętuje w danym procesie) instancję z krotki parametrów."""
    return make_instance(**dict(key))


def _key(inst_kwargs):
    return tuple(sorted(inst_kwargs.items()))


def _run_sa(task):
    """Jedno uruchomienie SA. Zwraca wiersz wyników."""
    meta, inst_kwargs, sa_kwargs, seed = task
    inst = _instance(_key(inst_kwargs))
    layout, info = simulated_annealing(inst, seed=seed, **sa_kwargs)
    assert is_feasible(inst, layout)
    empty = evaluate(inst, new_layout(inst))[0]
    return {
        **meta,
        "seed": seed,
        **sa_kwargs,
        "score": info["best_score"],
        "initial_score": info["initial_score"],
        "leak_pct": 100 * info["best_score"] / empty,
        "time": info["time"],
        "iterations": info["iterations"],
        "accepted": info["accepted_moves"],
        "spent": float((layout * inst.cost).sum()),
    }


def _run_greedy(task):
    """Greedy krańcowy jako punkt odniesienia dla danej instancji."""
    meta, inst_kwargs = task
    inst = _instance(_key(inst_kwargs))
    start = time.perf_counter()
    layout = greedy_marginal(inst)
    elapsed = time.perf_counter() - start
    score = evaluate(inst, layout)[0]
    empty = evaluate(inst, new_layout(inst))[0]
    return {
        **meta,
        "cells": len(inst.cells),
        "variables": len(inst.cells) * inst.K,
        "empty_leak": empty,
        "greedy_score": score,
        "greedy_leak_pct": 100 * score / empty,
        "greedy_time": elapsed,
    }


# ---------------------------------------------------------------------------
# Pomocnicze
# ---------------------------------------------------------------------------

def _write_csv(rows, path):
    if not rows:
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _style(ax):
    ax.grid(axis="y", color=COLOR_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(COLOR_TEXT)
    ax.tick_params(colors=COLOR_TEXT)


def _stats(values):
    v = np.asarray(values, float)
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0, v.min(), v.max()


# ---------------------------------------------------------------------------
# Serie eksperymentów
# ---------------------------------------------------------------------------

def experiment_seeds(pool, n_seeds, out):
    print(f"\n=== 1. Seria ziaren: {n_seeds} uruchomień SA ===")
    greedy = pool.submit(_run_greedy, ({}, {})).result()
    tasks = [({"experiment": "seeds"}, {}, DEFAULT_SA, s) for s in range(n_seeds)]
    rows = list(pool.map(_run_sa, tasks))
    _write_csv(rows, out / "sa_seeds.csv")

    scores = np.array([r["score"] for r in rows])
    times = np.array([r["time"] for r in rows])
    mean, std, lo, hi = _stats(scores)
    g = greedy["greedy_score"]
    better = int((scores < g - 1e-9).sum())
    print(f"przeciek SA: średnia={mean:.1f}  odch.std={std:.1f}  "
          f"min={lo:.1f}  max={hi:.1f}  mediana={np.median(scores):.1f}")
    print(f"współczynnik zmienności: {100 * std / mean:.2f}%")
    print(f"czas SA: średnia={times.mean():.2f}s (min {times.min():.2f}s, "
          f"max {times.max():.2f}s)")
    print(f"greedy krańcowy: {g:.1f}  -> SA lepsze w {better}/{n_seeds} "
          f"przebiegach")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    bins = min(15, max(5, n_seeds // 2))
    ax.hist(scores, bins=bins, color=COLOR_SA, edgecolor="white",
            linewidth=2, label=f"SA ({n_seeds} ziaren)")
    ax.axvline(g, color=COLOR_GREEDY, linewidth=2,
               label=f"greedy krańcowy ({g:.0f})")
    ax.axvline(mean, color=COLOR_SA, linewidth=2, linestyle="--",
               label=f"średnia SA ({mean:.0f})")
    ax.set_xlabel("ważony przeciek HP (mniej = lepiej)")
    ax.set_ylabel("liczba przebiegów")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_title("Rozrzut wyników SA dla różnych ziaren")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    fig.savefig(out / "sa_seeds.png", dpi=120)
    plt.close(fig)
    return {"mean": mean, "std": std, "min": lo, "max": hi,
            "greedy": g, "better": better, "n": n_seeds}


def experiment_params(pool, n_seeds, out):
    print(f"\n=== 2. Wpływ parametrów SA ({n_seeds} ziaren na punkt) ===")
    greedy = pool.submit(_run_greedy, ({}, {})).result()["greedy_score"]

    tasks = []
    for param, values in PARAM_GRID.items():
        for value in values:
            sa_kwargs = {**DEFAULT_SA, param: value}
            meta = {"experiment": "params", "param": param, "value": value}
            tasks += [(meta, {}, sa_kwargs, s) for s in range(n_seeds)]
    rows = list(pool.map(_run_sa, tasks))
    _write_csv(rows, out / "sa_params.csv")

    fig, axes = plt.subplots(2, len(PARAM_GRID), figsize=(14, 7), sharey="row")
    for col, (param, values) in enumerate(PARAM_GRID.items()):
        print(f"\n{param}:")
        means, stds, tmeans, tstds = [], [], [], []
        for value in values:
            sub = [r for r in rows if r["param"] == param and r["value"] == value]
            m, s, lo, _ = _stats([r["score"] for r in sub])
            tm, ts, _, _ = _stats([r["time"] for r in sub])
            means.append(m); stds.append(s); tmeans.append(tm); tstds.append(ts)
            marker = "  (domyślna)" if value == DEFAULT_SA[param] else ""
            print(f"  {value:<8g} przeciek={m:8.1f} ± {s:6.1f}  min={lo:8.1f}  "
                  f"czas={tm:6.2f}s  iteracje={sub[0]['iterations']}{marker}")

        x = np.arange(len(values))
        labels = [f"{v:g}" for v in values]
        ax = axes[0, col]
        ax.errorbar(x, means, yerr=stds, color=COLOR_SA, linewidth=2,
                    marker="o", markersize=8, capsize=4, label="SA (średnia ± σ)")
        ax.axhline(greedy, color=COLOR_GREEDY, linewidth=2,
                   label="greedy krańcowy")
        ax.set_title(param)
        ax.set_xticks(x, labels)
        _style(ax)
        ax = axes[1, col]
        ax.errorbar(x, tmeans, yerr=tstds, color=COLOR_SA, linewidth=2,
                    marker="o", markersize=8, capsize=4)
        ax.set_xticks(x, labels)
        ax.set_xlabel(param)
        _style(ax)
    axes[0, 0].set_ylabel("ważony przeciek HP")
    axes[1, 0].set_ylabel("czas [s]")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Wpływ parametrów SA na jakość i czas "
                 "(pozostałe parametry domyślne)")
    fig.tight_layout()
    fig.savefig(out / "sa_params.png", dpi=120)
    plt.close(fig)


def experiment_scaling(pool, n_seeds, out):
    print(f"\n=== 3. Skalowanie i warianty instancji ({n_seeds} ziaren) ===")
    greedy_tasks, sa_tasks = [], []
    for group, items in SCALING_GROUPS.items():
        for label, kwargs in items:
            meta = {"experiment": "scaling", "group": group, "label": label}
            greedy_tasks.append((meta, kwargs))
            sa_tasks += [(meta, kwargs, DEFAULT_SA, s) for s in range(n_seeds)]

    greedy_futures = [pool.submit(_run_greedy, t) for t in greedy_tasks]
    sa_rows = list(pool.map(_run_sa, sa_tasks))
    greedy_rows = [f.result() for f in greedy_futures]

    summary = []
    for g in greedy_rows:
        sub = [r for r in sa_rows
               if r["group"] == g["group"] and r["label"] == g["label"]]
        m, s, lo, _ = _stats([r["score"] for r in sub])
        pm, ps, _, _ = _stats([r["leak_pct"] for r in sub])
        tm, _, _, _ = _stats([r["time"] for r in sub])
        summary.append({
            **g,
            "sa_mean": m, "sa_std": s, "sa_min": lo,
            "sa_leak_pct_mean": pm, "sa_leak_pct_std": ps,
            "sa_time_mean": tm,
            "sa_vs_greedy_pct": 100 * (m - g["greedy_score"]) / g["empty_leak"],
        })
    _write_csv(sa_rows, out / "sa_scaling_runs.csv")
    _write_csv(summary, out / "sa_scaling_summary.csv")

    for group in SCALING_GROUPS:
        print(f"\n{group}:")
        for r in (r for r in summary if r["group"] == group):
            print(f"  {r['label']:<14s} zmienne={r['variables']:5d}  "
                  f"SA={r['sa_mean']:8.1f} ± {r['sa_std']:6.1f} "
                  f"({r['sa_leak_pct_mean']:5.1f}%)  "
                  f"greedy={r['greedy_score']:8.1f} "
                  f"({r['greedy_leak_pct']:5.1f}%)  "
                  f"czas SA={r['sa_time_mean']:6.2f}s  "
                  f"greedy={r['greedy_time']:6.2f}s")

    groups = list(SCALING_GROUPS)
    widths = [len(SCALING_GROUPS[g]) for g in groups]
    fig, axes = plt.subplots(2, len(groups), figsize=(15, 7.5),
                             gridspec_kw={"width_ratios": widths})
    bar_w = 0.38
    for col, group in enumerate(groups):
        rows = [r for r in summary if r["group"] == group]
        x = np.arange(len(rows))
        labels = [r["label"] for r in rows]

        ax = axes[0, col]
        ax.bar(x - bar_w / 2 - 0.01, [r["sa_leak_pct_mean"] for r in rows],
               bar_w, yerr=[r["sa_leak_pct_std"] for r in rows],
               color=COLOR_SA, capsize=3, label="SA (średnia ± σ)")
        ax.bar(x + bar_w / 2 + 0.01, [r["greedy_leak_pct"] for r in rows],
               bar_w, color=COLOR_GREEDY, label="greedy krańcowy")
        ax.set_xticks(x, labels, rotation=15)
        ax.set_title(group)
        _style(ax)

        ax = axes[1, col]
        ax.bar(x - bar_w / 2 - 0.01, [r["sa_time_mean"] for r in rows],
               bar_w, color=COLOR_SA)
        ax.bar(x + bar_w / 2 + 0.01, [r["greedy_time"] for r in rows],
               bar_w, color=COLOR_GREEDY)
        ax.set_xticks(x, labels, rotation=15)
        _style(ax)
    axes[0, 0].set_ylabel("przeciek [% HP bez wież]")
    axes[1, 0].set_ylabel("czas [s]")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("SA a greedy krańcowy: większe mapy, budżety, warianty fal i wież")
    fig.tight_layout()
    fig.savefig(out / "sa_scaling.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------

def parse_arguments():
    parser = argparse.ArgumentParser(description="Etap 4: eksperymenty SA.")
    parser.add_argument("--quick", action="store_true",
                        help="Mniej ziaren (szybki test całego potoku).")
    parser.add_argument("--only", nargs="+", choices=["seeds", "params", "scaling"],
                        default=["seeds", "params", "scaling"],
                        help="Które serie uruchomić (domyślnie wszystkie).")
    parser.add_argument("--workers", type=int, default=None,
                        help="Liczba procesów (domyślnie: liczba rdzeni).")
    parser.add_argument("--output-dir", type=Path, default=Path("results/etap4"),
                        help="Katalog wyników (domyślnie: results/etap4).")
    return parser.parse_args()


def main():
    args = parse_arguments()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    n = {"seeds": 6, "params": 2, "scaling": 2} if args.quick else \
        {"seeds": 30, "params": 8, "scaling": 5}
    workers = args.workers or os.cpu_count()
    print(f"Procesy: {workers}, katalog wyników: {args.output_dir.resolve()}")

    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        if "seeds" in args.only:
            experiment_seeds(pool, n["seeds"], args.output_dir)
        if "params" in args.only:
            experiment_params(pool, n["params"], args.output_dir)
        if "scaling" in args.only:
            experiment_scaling(pool, n["scaling"], args.output_dir)
    print(f"\nŁączny czas: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    main()
