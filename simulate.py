"""NOWE (etap 2): fala jako zbiór pojedynczych przeciwników zamiast jednego "paska HP".

Symulator dyskretny w czasie (krok dt). Każdy przeciwnik ma własne HP, prędkość,
moment wejścia na ścieżkę i pozycję. Wieże w każdym kroku strzelają do
najdalej wysuniętego wroga w zasięgu, więc:
  * obrażenia ponad HP celu przepadają (overkill),
  * wieża nie zadaje obrażeń, gdy nikogo nie ma w zasięgu (luki między wrogami),
  * wieża obszarowa trafia do `aoe_hits` wrogów z roju naraz,
  * spowalniacz dzieli prędkość wroga przez (1 + sigma) -- tak jak w evaluate().
Wynik jest w tych samych jednostkach co evaluate(): ważony przeciek HP.
Używa macierzy inst.cov, więc zasięgi są identyczne jak w modelu "płynowym".
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Units:
    """Wszyscy przeciwnicy ze wszystkich fal jako płaskie tablice (indeks = wróg)."""
    wave: np.ndarray      # indeks fali f
    hp: np.ndarray        # aktualne HP
    hp0: np.ndarray       # HP startowe
    speed: np.ndarray     # pola/s
    t0: np.ndarray        # czas wejścia na ścieżkę [s]
    length: np.ndarray    # długość ścieżki (liczba pól)


def spawn_units(inst, seed=0):
    """Rozbija każdą falę na n przeciwników wg parametrów Wave.gap / Wave.hp_jitter."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("wave", "hp", "speed", "t0", "length")}
    for f, wv in enumerate(inst.waves):
        en = inst.enemies[wv.enemy]
        jit = rng.uniform(1 - wv.hp_jitter, 1 + wv.hp_jitter, wv.n)
        cols["wave"] += [f] * wv.n
        cols["hp"] += list(en.hp * jit)
        cols["speed"] += [en.speed] * wv.n
        cols["t0"] += list(np.arange(wv.n) * wv.gap)
        cols["length"] += [len(inst.paths[wv.path])] * wv.n
    a = {k: np.array(v, float) for k, v in cols.items()}
    return Units(a["wave"].astype(int), a["hp"].copy(), a["hp"], a["speed"], a["t0"],
                 a["length"].astype(int))


def simulate(inst, x, dt=0.05, seed=0, t_max=600.0):
    """Zwraca (ważony przeciek HP, przeciek per fala, zabici per fala, liczność fal)."""
    u = spawn_units(inst, seed)
    N = len(u.hp)
    s = np.zeros(N)                                  # pozycja na ścieżce (w polach)
    done = np.zeros(N, bool)                         # zabity albo dotarł do bazy
    leak = np.zeros(inst.F)
    killed = np.zeros(inst.F, int)

    placed = list(zip(*np.nonzero(x)))
    slow_cov = np.zeros((inst.F, inst.P), bool)      # [f,p]: odcinek pod spowalniaczem
    shooters = []                                    # (cov[f,p], obrażenia/s per fala, ilu trafia)
    for c, k in placed:
        t = inst.towers[k]
        if t.slow:
            slow_cov |= inst.cov[c, k]
            continue
        dmg = np.array([t.dps * t.mult.get(w.enemy, 1.0) for w in inst.waves])
        hits = np.array([t.aoe_hits if inst.enemies[w.enemy].swarm else 1 for w in inst.waves])
        shooters.append((inst.cov[c, k], dmg, hits))
    slow_factor = 1.0 / (1.0 + inst.sigma)

    t = 0.0
    while not done.all() and t < t_max:
        active = ~done & (u.t0 <= t)
        idx = np.nonzero(active)[0]
        if len(idx):
            cell = s[idx].astype(int)
            # --- strzały wież (cel: najdalej wysunięty wróg w zasięgu) ---
            for cov, dmg, hits in shooters:
                in_rng = cov[u.wave[idx], cell] & (u.hp[idx] > 0)
                if not in_rng.any():
                    continue
                tgt = idx[in_rng][np.argsort(-(s[idx][in_rng] / u.length[idx][in_rng]))]
                tgt = tgt[:max(1, int(hits[u.wave[tgt[0]]]))]   # AoE: kilku z roju
                u.hp[tgt] -= dmg[u.wave[tgt]] * dt      # nadmiar ponad HP przepada
            dead = idx[u.hp[idx] <= 0]
            np.add.at(killed, u.wave[dead], 1)
            done[dead] = True
            # --- ruch żywych ---
            alive = idx[u.hp[idx] > 0]
            slowed = slow_cov[u.wave[alive], s[alive].astype(int)]
            s[alive] += u.speed[alive] * np.where(slowed, slow_factor, 1.0) * dt
            out = alive[s[alive] >= u.length[alive]]  # dotarli do bazy
            np.add.at(leak, u.wave[out], u.hp[out])
            done[out] = True
        t += dt
    n = np.array([w.n for w in inst.waves])
    return float((inst.w * leak).sum()), leak, killed, n
