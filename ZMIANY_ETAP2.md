# Etap 2: fala jako zbiór przeciwników

Wszystkie zmiany w kodzie mają komentarz `NOWE (etap 2)` (`grep -rn "NOWE (etap 2)" *.py`).

## Co się zmieniło

| Plik | Zmiana |
|---|---|
| `maps.py` | `Wave` ma 2 nowe parametry: `gap` (odstęp [s] między kolejnymi wrogami, domyślnie 0.5) i `hp_jitter` (rozrzut HP pojedynczego wroga, domyślnie 0). |
| `simulate.py` | **Nowy plik.** `spawn_units()` rozbija każdą falę na `n` osobnych przeciwników. `simulate()` przepuszcza ich po ścieżce w krokach czasu `dt`. |
| `test_simulate.py` | **Nowy plik.** Testy: liczba wrogów i suma HP się zgadzają; bez wież nikt nie ginie; z wieżami przeciek spada. |
| `run_baselines.py` | Po starych wynikach drukuje tabelę: model płynowy vs symulacja dla każdego układu. |

`eval.py` (model płynowy) i baseline'y zostały **bez zmian**: optymalizacja dalej używa szybkiego `evaluate()`, a symulator sprawdza znalezione układy.

## Jak działa symulator

Każdy wróg ma własne HP, prędkość, czas wejścia na ścieżkę (`i * gap`) i pozycję. W każdym kroku `dt`:

1. Każda wieża obrażeń wybiera z wrogów w zasięgu tego, który zaszedł najdalej, i zadaje mu `dps * mult * dt`. Wieża `aoe` trafia naraz `aoe_hits` wrogów z roju (`swarm`).
2. Obrażenia ponad HP celu przepadają (overkill). Wieża, w której zasięgu nikogo nie ma, nic nie zadaje.
3. Wróg na polu pod spowalniaczem idzie z prędkością `speed / (1 + sigma)`, tak samo jak w `evaluate()`.
4. Wróg, który dojdzie do końca ścieżki, dolicza swoje pozostałe HP do przecieku.

Zasięgi biorę z tej samej macierzy `inst.cov`, więc oba modele widzą identyczną geometrię. `simulate()` zwraca `(ważony przeciek, przeciek per fala, zabici per fala, liczba wrogów per fala)`. Pierwsza wartość jest w tych samych jednostkach co `evaluate()`. Jeden przebieg trwa około 0.2 s.

## Wyniki (`python run_baselines.py`, budżet 100)

| Układ | Model płynowy | Symulacja | Zabici |
|---|---:|---:|---:|
| losowy (najlepszy) | 2420.2 | 1739.8 | 41/68 |
| najbliżej ścieżki | 2422.9 | 1719.6 | 44/68 |
| greedy w próżni | 1765.1 | 1339.2 | 49/68 |
| greedy krańcowy | **1570.8** | **1193.0** | 48/68 |

Ranking metod jest w obu modelach taki sam. Model płynowy jest bardziej pesymistyczny, bo zakłada, że wieża zadaje obrażenia tylko przez czas przejścia jednego wroga (`tau`). W symulacji wrogowie idą jeden po drugim, więc wieża strzela przez cały czas przechodzenia fali. Tę różnicę można zmniejszać albo zwiększać parametrem `gap`. Rój (40 wrogów) ginie cały w każdym układzie. Najsłabiej wypada fala opancerzona (`armored`).

## Następny krok (nie zrobiony)

PDF proponuje MILP w PuLP (rozdz. 3), czyli `x`, `z_p`, `r_p` z ograniczeniami 1–6 osobno dla każdej fali i nasyceniem `z ≤ r`. Wtedy:
- `greedy krańcowy` można porównać z optimum i policzyć lukę optymalności,
- `simulate()` posłuży do eksperymentu 4 z PDF (zgodność modelu z symulacją).
