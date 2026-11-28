# Instalacja

## Wymagania

- Claude Code, claude.ai z włączonymi Skills, albo Claude API.
- Do skryptów `hedge-fund-blueprint`: Python 3.11+ z `numpy`, `pandas`, `cvxpy`.
- Do kodu w `references/` innych Skills: biblioteki wymienione w danym pliku
  (na przykład `statsmodels`, `arch`, `scikit-learn`, `lightgbm`, `torch`).

## Claude Code: plugin

Instaluje wszystkie dziesięć Skills i pozwala je aktualizować.

```
/plugin install quant-skills --marketplace Ricko12vPL/claude-code-skills
```

Starsze wersje Claude Code wymagają dwóch kroków:

```
/plugin marketplace add Ricko12vPL/claude-code-skills
/plugin install quant-skills@ricko12vpl-skills
```

Skills z pluginu mają prefiks, na przykład `/quant-skills:hedge-fund-blueprint`.

## Claude Code: kopiowanie folderów

Personal Skills, dostępne we wszystkich projektach:

```bash
git clone https://github.com/Ricko12vPL/claude-code-skills
mkdir -p ~/.claude/skills
cp -r claude-code-skills/skills/* ~/.claude/skills/
```

Project Skills, tylko w jednym repozytorium (można je commitować dla zespołu):

```bash
mkdir -p .claude/skills
cp -r /sciezka/do/claude-code-skills/skills/* .claude/skills/
```

Pojedynczy Skill:

```bash
cp -r claude-code-skills/skills/hedge-fund-blueprint ~/.claude/skills/
```

Każdy Skill musi być osobnym folderem z plikiem `SKILL.md` bezpośrednio w środku:
`~/.claude/skills/hedge-fund-blueprint/SKILL.md`.

## claude.ai

Spakuj folder Skilla do ZIP i wgraj go w ustawieniach Skills:

```bash
cd claude-code-skills/skills
zip -r hedge-fund-blueprint.zip hedge-fund-blueprint -x "*/evals/*"
```

## Sprawdzenie

```bash
ls ~/.claude/skills/
# ai-engineering  hedge-fund-blueprint  machine-learning  python-programming  quantitative-finance
# senior-quantitative-developer  senior-quantitative-researcher
# senior-quantitative-trader  senior-systematic-trader  software-engineering
```

W Claude Code zapytaj "What skills are available?" albo wpisz `/` i poszukaj
nazwy Skilla. Potem daj zadanie, które powinno go uruchomić, na przykład:
"Chcę zbudować mały fundusz systematyczny. Co budować najpierw?".

Demo bramek, ze sklonowanego repozytorium (działa niezależnie od sposobu instalacji):

```bash
pip install numpy pandas cvxpy
python claude-code-skills/skills/hedge-fund-blueprint/scripts/run_gates.py
```

Oczekiwany koniec wyjścia: `7 of 7 gates passed on synthetic data`.

## Aktualizacja

- Plugin: najpierw `claude plugin marketplace update ricko12vpl-skills` (odświeża katalog), potem
  `claude plugin update quant-skills@ricko12vpl-skills` (aktualizuje zainstalowany plugin) i nowa sesja.
  Nowa wersja pojawia się po podbiciu pola `version` w `.claude-plugin/plugin.json`.
- Kopia folderów: `git pull` w sklonowanym repozytorium i ponowne `cp -r`.

## Migracja z wersji 2.x

Wersja 3.0 zmienia układ repozytorium:

| Było | Jest |
|---|---|
| `python-programming/` w katalogu głównym | `skills/python-programming/` |
| `quantitative-finance/Senior-Quantitative-Developer.SKILL.md` | `skills/senior-quantitative-developer/SKILL.md` |
| pozostałe trzy pliki `Senior-*.SKILL.md` | osobne foldery w `skills/` |

Pliki `Senior-*.SKILL.md` leżące obok `quantitative-finance/SKILL.md` nie były
wykrywane jako Skills, bo Skill musi być folderem z plikiem o nazwie `SKILL.md`.
Usuń stare kopie przed instalacją nowych:

```bash
rm -f ~/.claude/skills/quantitative-finance/Senior-*.SKILL.md
```

## Rozwiązywanie problemów

| Objaw | Przyczyna | Rozwiązanie |
|---|---|---|
| Skill nie pojawia się na liście | zły poziom zagnieżdżenia | ścieżka musi mieć postać `skills/<nazwa>/SKILL.md` |
| Skill jest na liście, ale się nie uruchamia | zadanie nie pasuje do opisu albo jest zbyt proste | wywołaj go wprost (`/nazwa`) albo opisz zadanie pełniej |
| Błąd parsowania frontmatter | uszkodzony YAML na początku `SKILL.md` | `python scripts/validate_skills.py` |
| `ModuleNotFoundError: cvxpy` w demo | brak zależności | `pip install numpy pandas cvxpy` |
| Zmiany w Skillu nie działają | sesja ma starą wersję | zacznij nową sesję albo `/reload-plugins` |
