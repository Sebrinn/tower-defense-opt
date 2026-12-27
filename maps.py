"""Instancja problemu: mapa, ścieżki, typy wież/wrogów, fale + macierze cov i A."""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class TowerType:
    name: str
    cost: float
    rng: float            # zasięg w polach
    dps: float            # obrażenia/s (0 dla spowalniacza)
    mult: dict = field(default_factory=dict)  # m_{k,e}
    aoe_hits: float = 1.0  # ilu wrogów z roju trafia naraz
    slow: bool = False


@dataclass
class EnemyType:
    name: str
    hp: float
    speed: float          # pola/s
    swarm: bool = False


@dataclass
class Wave:
    path: int             # indeks ścieżki
    enemy: str
    n: int
    weight: float = 1.0
    gap: float = 0.5        # odstęp czasowy [s] między wejściem kolejnych przeciwników
    hp_jitter: float = 0.0  # rozrzut HP pojedynczego wroga: hp * U(1-j, 1+j)


def expand_path(waypoints):
    """Łamana o osiowych odcinkach -> lista pól (x, y)."""
    cells = [waypoints[0]]
    for (x0, y0), (x1, y1) in zip(waypoints, waypoints[1:]):
        dx, dy = np.sign(x1 - x0), np.sign(y1 - y0)
        x, y = x0, y0
        while (x, y) != (x1, y1):
            x, y = x + dx, y + dy
            cells.append((x, y))
    return cells


class Instance:
    def __init__(self, size, paths, towers, enemies, waves, budget, sigma=0.5):
        # `size` może być liczbą (dotychczasowa plansza kwadratowa) albo
        # parą (width, height) dla planszy prostokątnej.
        if isinstance(size, (tuple, list)):
            self.width, self.height = map(int, size)
        else:
            self.width = self.height = int(size)
        if self.width < 2 or self.height < 2:
            raise ValueError("Wymiary planszy muszą wynosić co najmniej 2.")
        self.size = self.width if self.width == self.height else (self.width, self.height)
        self.budget, self.sigma = budget, sigma
        self.paths = [expand_path(p) for p in paths]
        if not self.paths or any(not path for path in self.paths):
            raise ValueError("Instancja musi zawierać co najmniej jedną niepustą ścieżkę.")
        if any(not (0 <= x < self.width and 0 <= y < self.height)
               for path in self.paths for x, y in path):
            raise ValueError("Ścieżka wychodzi poza planszę.")
        self.towers = towers
        self.enemies = {e.name: e for e in enemies}
        self.waves = waves
        on_path = {c for p in self.paths for c in p}
        self.cells = [(x, y) for x in range(self.width) for y in range(self.height)
                      if (x, y) not in on_path]            # zbiór C
        self.K = len(towers)
        self.F = len(waves)
        self.P = max(len(self.paths[w.path]) for w in waves)
        self.cost = np.array([t.cost for t in towers])
        self.is_slow = np.array([t.slow for t in towers])
        self.H = np.array([w.n * self.enemies[w.enemy].hp for w in waves])
        self.w = np.array([w.weight for w in waves])
        self._build()

    def _build(self):
        C, K, F, P = len(self.cells), self.K, self.F, self.P
        pos = np.array(self.cells, float)
        self.cov = np.zeros((C, K, F, P), bool)
        self.A = np.zeros((C, K, F, P))
        self.tau = np.zeros((F, P))
        for f, wv in enumerate(self.waves):
            en = self.enemies[wv.enemy]
            path = np.array(self.paths[wv.path], float)
            self.tau[f, :len(path)] = 1.0 / en.speed       # czas na jednym polu
            d = np.linalg.norm(pos[:, None, :] - path[None, :, :], axis=2)
            for k, t in enumerate(self.towers):
                c = d <= t.rng
                self.cov[:, k, f, :len(path)] = c
                if not t.slow:
                    hits = t.aoe_hits if en.swarm else 1.0
                    m = t.mult.get(wv.enemy, 1.0)
                    self.A[:, k, f, :len(path)] = (
                        c * t.dps * m * hits * self.tau[f, :len(path)])


def default_instance(budget=100, sigma=0.5):
    return make_instance(budget=budget, sigma=sigma)


def make_instance(size=20, budget=100, sigma=0.5, wave_scale=1.0, hp_scale=1.0,
                  tower_range_scale=1.0, tower_cost_scale=1.0):
    r, c = tower_range_scale, tower_cost_scale
    towers = [
        TowerType("single", 10 * c, 3.0 * r, 10, {"fast": 1.0, "armored": 0.4, "swarm": 1.0}),
        TowerType("aoe", 15 * c, 2.5 * r, 6, {"fast": 0.8, "armored": 0.3, "swarm": 1.0}, aoe_hits=4),
        TowerType("antiarmor", 14 * c, 3.0 * r, 8, {"fast": 0.6, "armored": 1.5, "swarm": 0.5}),
        TowerType("slow", 8 * c, 3.0 * r, 0, slow=True),
    ]
    enemies = [EnemyType("fast", 30 * hp_scale, 2.0),
               EnemyType("armored", 200 * hp_scale, 0.7),
               EnemyType("swarm", 15 * hp_scale, 1.0, swarm=True)]
    base_paths = [[(0, 3), (10, 3), (10, 12), (19, 12)],
                  [(0, 17), (6, 17), (6, 8), (14, 8), (14, 19)],
                  [(19, 0), (19, 5), (12, 5), (12, 12)]]
    # Współrzędna 19 (krawędź planszy) przechodzi na size - 1; zaokrąglenie
    # zachowuje osiowość odcinków, bo punkty wspólne mają te same współrzędne.
    scale = (size - 1) / 19
    paths = [[(int(round(x * scale)), int(round(y * scale))) for x, y in p]
             for p in base_paths]
    waves = [Wave(0, "fast", max(1, round(20 * wave_scale))),
             Wave(1, "armored", max(1, round(8 * wave_scale))),
             Wave(2, "swarm", max(1, round(40 * wave_scale)))]
    return Instance(size, paths, towers, enemies, waves, budget, sigma)


def make_random_instance(width, height, seed, budget=None, sigma=0.5):
    """Tworzy powtarzalną losową instancję z trzema niezależnymi ścieżkami.

    Każda ścieżka biegnie od lewej do prawej krawędzi. Jej wysokość jest
    losowana dla kolejnych kolumn, a przejścia między wysokościami są osiowe.
    Dzięki monotonicznemu wzrostowi współrzędnej x ścieżka nie zapętla się.
    """
    width, height = int(width), int(height)
    if width < 5 or height < 5:
        raise ValueError("Losowe mapy wymagają wymiarów co najmniej 5×5.")
    rng = np.random.default_rng(seed)
    template = make_instance(size=min(width, height), budget=100, sigma=sigma)

    paths = []
    for _ in range(3):
        y = int(rng.integers(1, height - 1))
        waypoints = [(0, y)]
        for x in range(1, width):
            next_y = int(rng.integers(1, height - 1))
            if next_y != y:
                waypoints.append((x - 1, next_y))
                y = next_y
            waypoints.append((x, y))
        paths.append(waypoints)

    waves = [Wave(0, "fast", max(1, round(20 * width * height / 400))),
             Wave(1, "armored", max(1, round(8 * width * height / 400))),
             Wave(2, "swarm", max(1, round(40 * width * height / 400)))]
    if budget is None:
        budget = 100 * width * height / 400
    return Instance((width, height), paths, template.towers,
                    list(template.enemies.values()), waves, budget, sigma)
