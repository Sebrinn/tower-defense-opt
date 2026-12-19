"""Wspólna funkcja oceny rozmieszczenia wież."""

import numpy as np


def new_layout(inst):
    """Tworzy pustą planszę decyzyjną: wiersze to pola, kolumny to typy wież."""
    return np.zeros((len(inst.cells), inst.K), dtype=int)


def is_feasible(inst, layout):
    """Sprawdza, czy układ spełnia ograniczenia problemu."""
    if layout.shape != (len(inst.cells), inst.K):
        return False

    # Zmienne decyzyjne muszą być binarne.
    if not np.all((layout == 0) | (layout == 1)):
        return False

    # Na jednym polu może stać najwyżej jedna wieża.
    if np.any(layout.sum(axis=1) > 1):
        return False

    # Łączny koszt wież nie może przekroczyć dostępnego budżetu.
    total_cost = float((layout * inst.cost).sum())
    return total_cost <= inst.budget + 1e-9


def evaluate(inst, layout):
    """Zwraca (ważony przeciek HP, przeciek osobno dla każdej fali).

    Niższy wynik oznacza lepsze rozmieszczenie wież.
    """
    # Macierze inst.A i inst.cov mają wymiary: pole, typ wieży, fala, odcinek.
    # Liczymy tylko po polach z wieżą – puste pola nic nie wnoszą, a na dużych
    # mapach to wielokrotne przyspieszenie (etap 4).
    rows = np.flatnonzero(layout.any(axis=1))
    placed = layout[rows]

    # Spowalniacze nie zadają obrażeń, ale aktywują premię sigma.
    slow_towers = placed * inst.is_slow
    slowed_segments = np.einsum(
        "ck,ckfp->fp", slow_towers, inst.cov[rows]
    ) > 0

    damage_towers = placed * ~inst.is_slow
    raw_damage = np.einsum(
        "ck,ckfp->fp", damage_towers, inst.A[rows]
    )

    # Na odcinkach objętych spowolnieniem obrażenia są zwiększone.
    damage = raw_damage * (1 + inst.sigma * slowed_segments)

    # Nie można zadać więcej obrażeń niż pozostałe HP danej fali.
    killed_hp = np.minimum(damage.sum(axis=1), inst.H)
    leak_per_wave = inst.H - killed_hp
    weighted_leak = float((inst.w * leak_per_wave).sum())

    return weighted_leak, leak_per_wave
