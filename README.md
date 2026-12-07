# Claude Code Skills: quant finance, Python, software engineering, ML

Dziesięć Skills dla Claude (Claude Code, claude.ai, API) w formacie
[Agent Skills](https://agentskills.io/specification). Każdy Skill to folder
w `skills/` z plikiem `SKILL.md`, a część ma też `references/` i `scripts/`.

## Skills

| Skill | Kiedy Claude po niego sięga | Zawartość |
|---|---|---|
| `hedge-fund-blueprint` | budowa lub przegląd całej platformy funduszu systematycznego; pytania "co budować najpierw" i "czy to jest gotowe" | mapa czterech warstw, build sheet z bramkami "done when", cykl życia transakcji, trzy równania, 4 pliki referencyjne, 9 przetestowanych skryptów |
| `quantitative-finance` | jeden problem quant: backtest, sygnał, statystyka szeregów, portfel, ryzyko, koszty, market making, opcje, filtry i reżimy; wybór biblioteki open source; plan nauki | pięć pytań przed zaufaniem wynikowi, konwencje, wzory, 7 plików z działającym kodem, plany czytania dla 30 celów (półka hft.md), mapa około 195 projektów open source (quantleak) |
| `ai-engineering` | budowa i ocena aplikacji na LLM (prompty, RAG, agenci, ewaluacja, finetuning, koszt i latencja), wyjaśnianie działania modeli, plan nauki AI dla inżyniera | kwintesencja AI Foundations Roadmap (learn.aiforswes.com) i jej 12 źródeł: drabina adaptacji, ewaluacja, 4 pliki referencyjne, kalkulator KV cache i roofline |
| `senior-quantitative-developer` | infrastruktura tradingowa, latencja, odporność, gotowość produkcyjna | workflow pomiaru, reguły hot path, szablon raportu zmiany |
| `senior-quantitative-researcher` | badanie i walidacja sygnału na poziomie instytucjonalnym | pre-rejestracja, pipeline, kryteria dowodu, szablon raportu badawczego |
| `senior-systematic-trader` | prowadzenie strategii na żywo: TCA, canary, incydenty, uzgodnienia | rutyna dzienna, czytanie TCA, change request, playbook incydentów |
| `senior-quantitative-trader` | decyzje na poziomie portfela: alokacja ryzyka, sizing, hedging, drawdown | zasady alokacji, reguły drawdown, szablon przeglądu okresowego |
| `python-programming` | pisanie, przegląd i debugowanie kodu Python | domyślne wybory dla Python 3.11+, typy, błędy, async, testy, pułapki, 2 pliki referencyjne |
| `software-engineering` | projektowanie systemów, ADR, code review, API, migracje | proces projektowy, wybór architektury, niezawodność, przegląd kodu, 3 pliki referencyjne |
| `machine-learning` | trenowanie, ewaluacja, debugowanie i wdrażanie modeli | podział danych, metryki, wybór modelu, checklista wycieków, 3 pliki referencyjne |

## Hedge Fund Blueprint

Nowy Skill opisuje fundusz ilościowy jako jedną pętlę: dane, research,
produkcja, operacje i z powrotem do researchu. Prowadzi przez sześć buildów
w kolejności zależności. Każdy build ma bramkę, czyli funkcję zwracającą linie
PASS/FAIL na Twoich danych.

| # | Build | Zacznij od | Gotowe, gdy |
|---|---|---|---|
| 01 | Data store | Parquet, DuckDB | dowolny przeszły dzień odtwarza się dokładnie, razem z universum |
| 02 | Backtester | Python, Polars | te same surowe dane dają ten sam wynik, za każdym razem |
| 03 | Risk model | PCA lub czynniki stylu | prognozowana zmienność śledzi zrealizowaną |
| 04 | Signals | ridge, gradient boosting | przewaga przeżywa koszty na danych, których model nie widział |
| 05 | Optimizer | cvxpy | ryzyko i obrót mieszczą się w limitach |
| 06 | Execution | API brokera, konto paper | wypełnienia paper zgadzają się z kosztami z backtestu |

Demo wszystkich bramek na syntetycznym rynku (około 20 sekund):

```bash
pip install numpy pandas cvxpy
python skills/hedge-fund-blueprint/scripts/run_gates.py
```

Demo potwierdza, że kod referencyjny działa. O prawdziwym funduszu nie mówi nic:
build jest gotowy dopiero wtedy, gdy jego bramka przechodzi na realnych danych.
Skill to plan inżynierski, a nie porada inwestycyjna.

## Instalacja

Jako plugin Claude Code (wszystkie Skills naraz, z aktualizacjami):

```
/plugin install quant-skills --marketplace Ricko12vPL/claude-code-skills
```

Albo przez skopiowanie folderów:

```bash
git clone https://github.com/Ricko12vPL/claude-code-skills
mkdir -p ~/.claude/skills && cp -r claude-code-skills/skills/* ~/.claude/skills/   # wszystkie projekty
# lub tylko bieżący projekt:
# mkdir -p .claude/skills && cp -r claude-code-skills/skills/* .claude/skills/
```

Szczegóły, claude.ai i rozwiązywanie problemów: [INSTALLATION.md](INSTALLATION.md).

## Użycie

Skills uruchamiają się same na podstawie opisu. Wystarczy opisać zadanie:

| Prośba | Skill |
|---|---|
| "Chcę zbudować mały fundusz systematyczny, od czego zacząć?" | `hedge-fund-blueprint` |
| "Mój backtest pokazuje Sharpe 4, czy to realne?" | `quantitative-finance` |
| "Zredukuj P99 latencji feed handlera" | `senior-quantitative-developer` |
| "Zwaliduj ten sygnał momentum walk-forward z kosztami" | `senior-quantitative-researcher` |
| "Slippage wzrósł, zrób raport TCA" | `senior-systematic-trader` |
| "Jesteśmy w drawdownie, ciąć pozycję czy trzymać?" | `senior-quantitative-trader` |
| "Dodaj type hints i testy do tego modułu" | `python-programming` |
| "Zrób review tego PR" | `software-engineering` |
| "Model świetny na walidacji, słaby na produkcji" | `machine-learning` |
| "RAG czy finetuning? Jak to ocenić?" | `ai-engineering` |
| "Co przeczytać, żeby zbudować bota market-making?" | `quantitative-finance` |

Skill można też wywołać wprost, na przykład `/hedge-fund-blueprint`
(po instalacji pluginem: `/quant-skills:hedge-fund-blueprint`).
Więcej przykładów: [EXAMPLES.md](EXAMPLES.md), [PROMPTS.md](PROMPTS.md),
[PROMPTS_PL.md](PROMPTS_PL.md).

## Struktura repozytorium

```
skills/
  hedge-fund-blueprint/     SKILL.md, references/, scripts/, evals/
  quantitative-finance/     SKILL.md, references/
  ai-engineering/           SKILL.md, references/, scripts/
  senior-quantitative-developer/
  senior-quantitative-researcher/
  senior-systematic-trader/
  senior-quantitative-trader/
  python-programming/       SKILL.md, references/
  software-engineering/     SKILL.md, references/
  machine-learning/         SKILL.md, references/
plugins/exec-desk/          osobny plugin: Exec Desk (agenci, hooki, dziennik decyzji)
scripts/validate_skills.py  walidator formatu
.claude-plugin/             manifest pluginu i marketplace
```

`SKILL.md` jest krótki (około 90 do 180 linii) i mówi, jak pracować. Kod i szczegóły
leżą w `references/` i ładują się tylko wtedy, gdy są potrzebne.

## Exec Desk: biurko zarządu obok głównej sesji

Drugi, niezależny plugin w tym repozytorium. Działa w osobnym terminalu obok sesji,
w której powstaje kod: koordynator przyjmuje pytanie, cztery role (CEO, COO, CFO, CTO)
piszą niezależne stanowiska, niezależny Board je podważa, a decyzję podejmuje człowiek.
Każda decyzja trafia do dziennika z właścicielem, oczekiwanym wynikiem i datą przeglądu,
więc po czasie da się policzyć, jak trafne były rady. Plugin sam dopasowuje się do
projektu, w którym go włączysz.

Instalacja tylko w jednym projekcie (w katalogu tego projektu):

```bash
claude plugin marketplace add Ricko12vPL/claude-code-skills
claude plugin install exec-desk@ricko12vpl-skills --scope local
```

Potem raz w sesji Claude Code: `/exec-desk:init` (profil projektu) i `/exec-desk:setup`
(komenda `exd`). Od tej chwili w drugim terminalu wystarczy wpisać `exd`.

Szczegóły: [plugins/exec-desk/README.md](plugins/exec-desk/README.md),
architektura: [plugins/exec-desk/docs/ARCHITECTURE.md](plugins/exec-desk/docs/ARCHITECTURE.md).
Licencja MIT.

## Weryfikacja

```bash
pip install pyyaml
python scripts/validate_skills.py
```

Walidator sprawdza frontmatter, zgodność nazwy z folderem, limity długości,
istnienie plików, do których odsyła `SKILL.md`, składnię skryptów i brak emoji.
To samo uruchamia CI przy każdym pull requeście. Co zostało sprawdzone, a co
nie: [VERIFICATION.md](VERIFICATION.md).

## Dokumentacja Skills

- [Agent Skills: specyfikacja](https://agentskills.io/specification)
- [Skills w Claude Code](https://code.claude.com/docs/en/skills)
- [Pluginy i marketplace](https://code.claude.com/docs/en/plugin-marketplaces)
