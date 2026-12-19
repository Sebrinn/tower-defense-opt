# Tower Defense Optimization

Projekt porównuje metody rozmieszczania wież w grze typu Tower Defense. Celem jest
znalezienie takiego układu wież, aby zminimalizować ważony przeciek punktów życia
przeciwników przy ograniczonym budżecie.

## Wymagania

- Python 3.10 lub nowszy
- NumPy
- Matplotlib
- PuLP (model MILP; zalecane)

## Instalacja

W katalogu projektu utwórz i aktywuj środowisko wirtualne:

```bash
python -m venv .venv
```

Linux / macOS:

```bash
source .venv/bin/activate
```

Windows (PowerShell):

```powershell
.venv\Scripts\Activate.ps1
```

Zainstaluj zależności:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jeśli chcesz uruchamiać wyłącznie heurystyki i nie potrzebujesz MILP, możesz
zainstalować same podstawowe biblioteki:

```bash
python -m pip install numpy matplotlib
```

## Uruchomienie

Całe porównanie uruchamia jeden plik:

```bash
python run_baselines.py
```

Program kolejno:

1. tworzy domyślną instancję planszy i fal przeciwników,
2. uruchamia losowy baseline, heurystyki zachłanne i symulowane wyżarzanie,
3. próbuje rozwiązać model MILP (jeśli PuLP i solver są dostępne),
4. porównuje wyniki modelu płynowego z symulacją pojedynczych przeciwników,
5. generuje wykresy i zapisuje je w katalogu `results/`.

MILP jest opcjonalny z punktu widzenia uruchomienia programu. Jeśli PuLP nie jest
zainstalowane albo solver nie może rozwiązać modelu, pozostałe metody nadal zostaną
uruchomione.

### Opcje

Można zmienić ziarno losowości, katalog wynikowy i limit czasu MILP:

```bash
python run_baselines.py --seed 123
python run_baselines.py --output-dir wyniki/eksperyment_1
python run_baselines.py --milp-time-limit 60
```

Dostępne opcje można też wyświetlić poleceniem:

```bash
python run_baselines.py --help
```

## Wyniki

Po zakończeniu działania w katalogu `results/` (lub wskazanym przez
`--output-dir`) powinny znaleźć się:

- `baselines.png` – porównanie ważonego przecieku dla metod,
- `sim_vs_fluid.png` – porównanie modelu płynowego z symulacją pojedynczych wrogów,
- `layouts.png` – wizualizacja wybranych rozmieszczeń wież.

Niższy ważony przeciek oznacza lepszy wynik.

## Etap 4: eksperymenty z symulowanym wyżarzaniem

Etap 4 sprawdza, czy wynik SA z etapu 3 jest typowy, czy zależy od szczęśliwego
losowania, jak parametry algorytmu wpływają na jakość i czas oraz jak SA zachowuje
się przy większej przestrzeni rozwiązań. Punktem odniesienia jest greedy krańcowy.

```bash
python experiments_sa.py            # pełne eksperymenty (~1,5 min na 12 rdzeniach)
python experiments_sa.py --quick    # okrojona wersja do szybkiego sprawdzenia
python experiments_sa.py --only seeds params --workers 4
```

Skrypt wykonuje trzy serie:

1. **seeds** – 30 uruchomień SA z różnymi ziarnami na domyślnej instancji
   (`sa_seeds.png`, `sa_seeds.csv`),
2. **params** – zmiana jednego parametru naraz (`cooling_rate`,
   `iterations_per_temp`, `min_temp_ratio`), 8 ziaren na punkt
   (`sa_params.png`, `sa_params.csv`),
3. **scaling** – mapy 20×20, 30×30, 40×40 (budżet proporcjonalny do rozmiaru),
   budżety 50–200 oraz warianty: liczniejsze fale, większe HP, mniejszy zasięg
   i niższy koszt wież; 5 ziaren na instancję (`sa_scaling.png`,
   `sa_scaling_summary.csv`, `sa_scaling_runs.csv`).

Wyniki trafiają do `results/etap4/`. Warianty instancji tworzy funkcja
`make_instance()` w `maps.py`; dla parametrów domyślnych zwraca ona dokładnie
`default_instance()`. Przeciek w serii scaling podawany jest też jako procent
przecieku planszy bez wież, aby można było porównywać różne instancje.

Przy okazji `evaluate()` liczy obrażenia tylko po polach, na których stoją wieże.
Wynik jest identyczny (sprawdza to `test_experiments.py`), a ocena jest
20–50 razy szybsza, co pozwala testować większe mapy. Czasy w eksperymentach są
mierzone przy równoległym uruchamianiu wielu procesów, więc należy je traktować
porównawczo, a nie jako czasy bezwzględne.

### Wnioski z przykładowego przebiegu

- **Powtarzalność:** dla 30 ziaren przeciek SA wynosi 1499 ± 32 (min 1450,
  max 1567, współczynnik zmienności ok. 2%). SA był lepszy od greedy krańcowego
  (1571) we wszystkich 30 przebiegach, więc przewaga z etapu 3 nie jest
  przypadkowa, choć sam wynik konkretnego przebiegu zależy od ziarna.
- **Parametry:** wolniejsze chłodzenie, więcej iteracji na temperaturę i niższa
  temperatura końcowa poprawiają średni wynik i zmniejszają rozrzut, ale czas
  rośnie mniej więcej proporcjonalnie do liczby iteracji. Powyżej wartości
  domyślnych (0,95 / 100 / 0,001) zysk jest już niewielki; zbyt szybkie
  chłodzenie (0,8) lub wysoka temperatura końcowa (0,1) dają wyniki gorsze
  od greedy.
- **Skalowanie:** liczba iteracji SA nie zależy od rozmiaru instancji, więc na
  mapie 40×40 (5732 zmienne zamiast 1280) SA wypada gorzej od greedy
  (22,7% ± 5% wobec 15,9% przecieku) i ma duży rozrzut. Greedy z kolei rośnie
  czasowo szybciej niż SA. Przy większych mapach należy skalować liczbę iteracji
  SA albo startować z rozwiązania greedy.
- **Budżety i warianty:** przy małym budżecie i w wariancie bazowym SA wyraźnie
  wygrywa; przy budżecie 150–200 oraz dla liczniejszych fal, większego HP
  i mniejszego zasięgu obie metody dają podobne wyniki, a greedy bywa
  nieznacznie lepszy.

## Zawartość projektu

| Plik | Opis |
|---|---|
| `maps.py` | Definicje wież, przeciwników, fal, ścieżek, domyślnej instancji i jej wariantów (`make_instance`). |
| `eval.py` | Funkcja oceny rozmieszczenia oraz sprawdzanie ograniczeń. |
| `baselines.py` | Heurystyki bazowe: losowa, najbliżej ścieżki i algorytmy zachłanne. |
| `simulated_annealing.py` | Heurystyka symulowanego wyżarzania (Simulated Annealing). |
| `milp.py` | Model programowania liniowego całkowitoliczbowego (MILP) wykorzystujący PuLP. |
| `simulate.py` | Symulacja ruchu, ataków wież i przeciwników. |
| `plot.py` | Funkcje generujące wykresy i wizualizacje planszy. |
| `run_baselines.py` | Główny skrypt uruchamiający metody, symulację i generowanie wykresów. |
| `test_eval.py` | Prosty test funkcji oceny. |
| `test_simulate.py` | Testy podstawowego działania symulacji. |
| `test_milp.py` | Test modelu MILP; wymaga PuLP i działającego solvera. |
| `test_simulated_annealing.py` | Testy poprawności i powtarzalności SA. |
| `experiments_sa.py` | Etap 4: seria ziaren, wpływ parametrów i skalowanie SA. |
| `test_experiments.py` | Testy wariantów instancji i przyspieszonej funkcji oceny. |
| `requirements.txt` | Lista zależności Pythona. |
| `.gitignore` | Pliki i katalogi pomijane przez Git. |

## Uruchamianie testów

Testy są przygotowane do uruchomienia przez `pytest`:

```bash
python -m pip install pytest
python -m pytest -v
```

Test MILP zostanie pominięty, jeśli PuLP nie jest zainstalowane. Do pełnego testu
MILP potrzebny jest również solver obsługiwany przez PuLP.

## Uwaga o modelach

Wynik `evaluate()` pochodzi z uproszczonego modelu płynowego. `simulate()` śledzi
pojedynczych przeciwników w czasie, dlatego wyniki tych dwóch metod mogą się różnić.
Symulacja służy do dodatkowego porównania zachowania wybranych rozmieszczeń.
