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

## Zawartość projektu

| Plik | Opis |
|---|---|
| `maps.py` | Definicje wież, przeciwników, fal, ścieżek i domyślnej instancji problemu. |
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
