# Weryfikacja

Stan na 2026-11-28, wersja 3.1.0. Ten plik opisuje, co faktycznie zostało
sprawdzone i jak to powtórzyć, oraz czego nie sprawdzono.

## Format: walidator

```bash
pip install pyyaml
python scripts/validate_skills.py
```

Sprawdza dla każdego folderu w `skills/`: frontmatter YAML, `name` zgodne
z nazwą folderu (małe litery i myślniki, do 64 znaków), `description` do 1024
znaków i zaczynające się od "Use when", `SKILL.md` poniżej 500 linii, istnienie
każdego pliku `references/` i `scripts/`, do którego odsyła `SKILL.md`, to, że
każdy plik w `references/` jest wspomniany w `SKILL.md`, składnię plików `.py`
oraz brak emoji w plikach tekstowych repozytorium.

Wynik:

```
[PASS] ai-engineering  (156 lines)
[PASS] hedge-fund-blueprint  (185 lines)
[PASS] machine-learning  (138 lines)
[PASS] python-programming  (135 lines)
[PASS] quantitative-finance  (104 lines)
[PASS] senior-quantitative-developer  (99 lines)
[PASS] senior-quantitative-researcher  (97 lines)
[PASS] senior-quantitative-trader  (100 lines)
[PASS] senior-systematic-trader  (98 lines)
[PASS] software-engineering  (127 lines)
[PASS] no emoji in repository text files

11 of 11 checks passed
```

Manifest pluginu: `claude plugin validate .` kończy się `Validation passed`.

## Kod: uruchomiony, nie tylko przeczytany

| Co | Jak sprawdzono | Wynik |
|---|---|---|
| `hedge-fund-blueprint/scripts/` | `python skills/hedge-fund-blueprint/scripts/run_gates.py` na syntetycznym rynku | 7 z 7 bramek; kontrola negatywna (cecha liczona na pełnej próbie) jest wykrywana jako look-ahead |
| `quantitative-finance/references/*.md` | wykonanie wszystkich bloków Python i wywołanie każdej funkcji na danych syntetycznych | działa; half-life 6,8 przy prawdziwym 6,6; wkłady ryzyka w risk parity równe; Black-Litterman bez poglądów zwraca stopy implikowane |
| `python-programming/references/patterns.md` | wykonanie bloków, testy przez pytest | 5 testów przechodzi |
| `python-programming/references/project-setup.md` | parsowanie TOML i YAML, `uv init --package`, `uv add --dev` | zgodne z opisem |
| `machine-learning/references/tabular-recipes.md` | wykonanie na danych syntetycznych (scikit-learn, LightGBM, Optuna) | działa |
| `machine-learning/references/pytorch-training.md` | trening małej sieci na CPU, zapis i odczyt checkpointu | strata walidacyjna 0,64 do 0,06 |
| `machine-learning/references/production.md` | funkcja PSI wykonana; blok FastAPI tylko skompilowany | PSI 0,001 dla tej samej dystrybucji, 0,24 dla przesuniętej |
| `quantitative-finance/references/market-making.md`, `volatility-and-options.md`, `filters-and-regimes.md` | wykonanie wszystkich bloków Python | symulacja market makera na 300 ziarnach: podobny średni wynik, odchylenie 6,9 kontra 13,2; Black-Scholes 10,4506 / 5,5735 i zerowa luka parytetu; filtr Kalmana śledzi dryfującą betę |
| `ai-engineering/scripts/llm_math.py` | uruchomienie z asercjami | KV cache 6,7 GB i progi batcha 240 / 295 tokenów zgodne z liczbami z "How to Scale Your Model" |
| zapytania DuckDB w `hedge-fund-blueprint/references/data.md` | wykonanie na małej tabeli | zwracają opisane wiersze |

Środowisko: Python 3.13, numpy 2.5, pandas 3.0, cvxpy 1.9, scikit-learn 1.9,
statsmodels 0.15, arch 9.0, lightgbm 4.7, optuna 5.1, torch 2.15, duckdb 2.0.

## Zachowanie: test hedge-fund-blueprint z i bez Skilla

Trzy zadania z `skills/hedge-fund-blueprint/evals/`, każde wykonane raz przez
agenta ze Skillem i raz bez, ocenione względem asercji z folderów `graders/`.

| Zadanie | Ze Skillem | Bez Skilla |
|---|---|---|
| Plan budowy dla solo developera | 7/7 | 4/7 |
| Review backtestu przed wejściem na żywo | 8/8 | 8/8 |
| Krok konstrukcji portfela | 7/7 | 7/7 |
| Razem | 22/22 | 19/22 |
| Średnio tokenów / czasu | 165 tys. / 428 s | 125 tys. / 270 s |

Jak to czytać:

- Różnicę robi tylko zadanie planistyczne. Bez Skilla plan nie miał znacznika
  "kiedy wartość stała się znana" w danych, modelu ryzyka, optymalizatora ani
  atrybucji P&L zasilającej research.
- W dwóch pozostałych zadaniach model bazowy radzi sobie równie dobrze według
  asercji. Skill dodał tam uruchomienie bramek i linie PASS/FAIL jako dowód
  oraz umiejscowienie projektu na build sheet, czego asercje nie mierzą.
- Dwie asercje zadania planistycznego odzwierciedlają strukturę samego Skilla,
  więc z założenia mu sprzyjają.
- Jeden przebieg na konfigurację, bez oszacowania wariancji. To wskazówka,
  a nie pomiar.
- Skill kosztuje około 32% więcej tokenów i 59% więcej czasu.

Powtórzenie w Claude Code, z katalogu głównego repozytorium (płatne przebiegi modelu):

```bash
claude plugin eval . --eval-dir skills/hedge-fund-blueprint/evals --runs 1 \
  --allow-tools Write,Edit,Bash --scaffold
```

Tej komendy tutaj nie uruchomiono. Test powyżej wykonali agenci uruchomieni
z sesji, na tych samych promptach i asercjach. Po teście trzy asercje zostały
doprecyzowane (zmienność liczona z wag, spójność jednostek, test look-ahead),
bez zmiany ich sensu.

## Przegląd automatyczny

CodeRabbit zgłosił do pull requesta około 50 uwag. Każdą sprawdzono na kodzie.
Poprawione i przetestowane między innymi: obrót liczony od zdryfowanych wag
i brakujące zwroty w backteście wagowym, szczyt drawdownu z kapitałem
początkowym, half-life dla oscylujących spreadów, koszt przy braku historii
zmienności, obrót wejściowy w walidacji sygnału, rezerwacja ekspozycji dla
otwartych zleceń, zapis do logu przed zmianą księgi, ponowne otwarcie pliku
logu, niedozwolone wartości (NaN) w zleceniach i uzgodnieniach, podział
czasowy po znacznikach czasu, PSI dla stałej cechy, klucz idempotencji.

## Czego nie sprawdzono

- `ai-engineering` powstał z publicznie dostępnych materiałów: strony roadmapy, jej repozytorium, wersji
  esejowej Hamminga, streszczeń rozdziałów udostępnionych przez autorów, spisów treści repozytoriów
  towarzyszących oraz dwóch książek dostępnych w całości online (*Inference Engineering*, *How to Scale
  Your Model*). Pełnych tekstów płatnych książek nie czytano.
- Katalog projektów open source w `quantitative-finance` to zapis katalogu quantleak z 2026-11-28.
  Licencji, aktywności ani jakości kodu repozytoriów nie sprawdzano.
- Indeks hft.md jest generowany algorytmicznie; plany czytania zachowują jego kolejność pojęć,
  a książki dobrano ręcznie z tej samej półki.
- `ai-engineering` i nowych referencji quant nie testowano agentami.
- Pozostałych ośmiu Skills nie testowano agentami (stara wersja kontra nowa).
  Ich przebudowa opiera się na wytycznych pisania Skills i na uruchomieniu kodu.
- Trafności opisów (czy Skill uruchamia się wtedy, kiedy powinien) nie mierzono
  zestawem zapytań. Opisy napisano według zasady "Use when" z listą wyzwalaczy.
- Bramki `hedge-fund-blueprint` przeszły wyłącznie na danych syntetycznych.
- Fakty zależne od czasu (cykle rozliczeniowe, wersje narzędzi, ceny dostawców)
  mogą się zdezaktualizować. Skill każe je potwierdzać u źródła.
