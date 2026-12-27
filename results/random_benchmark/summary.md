# Raport benchmarku losowych map

- Liczba map: **20**
- Zakres szerokości i wysokości: **15–25** pól (losowane niezależnie)
- Powtórzenia SA na mapę: **5**
- Losowy baseline: najlepszy z **20** prób na mapę
- MILP: limit **300s**, maks. **2000** zmiennych

## Ranking (średni procent przecieku)

Niższy wynik jest lepszy. Procent liczony jest względem przecieku tej samej mapy bez wież.

| Miejsce | Model | Uruchomienia | Średnia ± odch. std. [%] | Mediana [%] | Średni czas [s] |
|---:|---|---:|---:|---:|---:|
| 1 | MILP | 20 | 7.76 ± 3.76 | 7.58 | 217.004 |
| 2 | simulated_annealing | 100 | 8.50 ± 4.60 | 8.52 | 2.053 |
| 3 | greedy_marginal | 20 | 10.15 ± 6.46 | 8.86 | 0.311 |
| 4 | greedy_vacuum | 20 | 26.75 ± 10.29 | 26.41 | 0.004 |
| 5 | random_best | 20 | 62.03 ± 6.09 | 62.35 | 0.348 |
| 6 | nearest | 20 | 66.25 ± 5.85 | 66.55 | 0.003 |

## MILP – statusy

- Mapa 1 (24×16): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.2891681689998 s; optimum potwierdzone: False.
- Mapa 2 (15×22): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 74.682835394 s; optimum potwierdzone: True.
- Mapa 3 (19×20): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 155.8502105970001 s; optimum potwierdzone: True.
- Mapa 4 (15×19): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 76.14578180099943 s; optimum potwierdzone: True.
- Mapa 5 (22×18): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.24209596499986 s; optimum potwierdzone: False.
- Mapa 6 (24×23): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.31273274400064 s; optimum potwierdzone: False.
- Mapa 7 (22×24): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.4535116200004 s; optimum potwierdzone: False.
- Mapa 8 (22×16): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 278.0394734700003 s; optimum potwierdzone: True.
- Mapa 9 (24×22): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.201393802 s; optimum potwierdzone: False.
- Mapa 10 (16×18): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 130.28020613700028 s; optimum potwierdzone: True.
- Mapa 11 (16×25): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 185.9148283730001 s; optimum potwierdzone: True.
- Mapa 12 (23×25): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.3684813790005 s; optimum potwierdzone: False.
- Mapa 13 (18×21): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.2930351969999 s; optimum potwierdzone: False.
- Mapa 14 (21×23): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.2386981969994 s; optimum potwierdzone: False.
- Mapa 15 (16×20): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 18.58001668399993 s; optimum potwierdzone: True.
- Mapa 16 (22×24): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.38485464400037 s; optimum potwierdzone: False.
- Mapa 17 (22×19): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.2899734900002 s; optimum potwierdzone: False.
- Mapa 18 (20×18): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 45.635522003000005 s; optimum potwierdzone: True.
- Mapa 19 (16×18): rozwiązanie: Solution Found; status solvera: Optimal; czas: 300.12687456799904 s; optimum potwierdzone: False.
- Mapa 20 (16×17): rozwiązanie: Optimal Solution Found; status solvera: Optimal; czas: 71.75146879800013 s; optimum potwierdzone: True.

## Interpretacja

Ranking porównuje jakość rozwiązań na wspólnych instancjach. Odchylenie standardowe obejmuje różnice między mapami, a dla SA także losowość kolejnych uruchomień. Czasy zależą od sprzętu i obciążenia systemu. Wynik MILP jest traktowany jako optimum wyłącznie wtedy, gdy solver potwierdził status Optimal; poprawne rozwiązanie znalezione po limicie czasu pozostaje wynikiem przybliżonym.
