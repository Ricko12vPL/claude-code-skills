# Open-source stack

Which open-source project to reach for, by job. The catalog is the quantleak.zip
"open-hf" directory of free trading systems (195 entries, read on 2026-11-28).
Names and one-line descriptions follow that page. Licences, activity and code
quality were not checked here, so check them before depending on anything.

Contents: rules for adopting a project, picks by job, the full catalog.

## Before adopting a project

1. **Read the code that touches money before giving it a key.** Order sending,
   key handling and anything that phones home. Use read-only or paper keys first,
   trade-only keys with withdrawal disabled after that.
2. **Paper or dry-run first.** A framework's backtest and its live path are two
   programs; find out where they differ.
3. **Check the licence.** GPL and AGPL engines constrain what you can ship; some
   "open" projects are source-available only.
4. **Check that it is alive**: recent commits, issues answered, a maintained fork
   if the original is archived.
5. **A strategy file is not an edge.** Public strategies are starting points for
   your own validation; widely shared parameters are crowded or overfit.
6. **A backtester is only as honest as its fill model.** Bar-based engines cannot
   answer questions about queue position or intraday impact.
7. **Free data has gaps.** Yahoo-style sources drop delisted companies and revise
   history; fine for learning, not for conclusions.

## Picks by job

| Job | Start with | Alternatives | Notes |
|---|---|---|---|
| Event-driven engine, research to live | NautilusTrader (Rust core, Python strategies) | LEAN (QuantConnect), Lumibot, Blankly | one code path for backtest and live is the point |
| Fast vectorized research | vectorbt | bt, Backtesting.py, PyBroker | for scanning ideas; confirm survivors in an event-driven engine |
| Order-book and HFT backtests | HftBacktest (order-book replay, queue and latency models) | NautilusTrader with book data | needed for market making and execution |
| Futures trend following | pysystemtrade | | a complete, opinionated production system to study |
| Crypto bots | Freqtrade (backtests, dry-run), Hummingbot (market making, arbitrage) | Jesse, OctoBot, Passivbot, BBGO, Barter | read the fee, funding and liquidation rules of the venue first |
| Options | QuantLib (pricing), py_vollib (Black-Scholes and implied vol), optopsy (strategy research) | FinancePy, rateslib (rates), optionlab, ThetaGang (an IBKR wheel bot to read) | |
| Portfolio construction | skfolio, Riskfolio-Lib, PyPortfolioOpt, cvxportfolio | | cvxportfolio includes costs and multi-period trading |
| Performance and factor analysis | QuantStats, Pyfolio Reloaded, Alphalens Reloaded, Empyrical Reloaded | ffn; PerformanceAnalytics in R | use the "Reloaded" forks; the originals are unmaintained |
| ML research platform | Qlib | Machine Learning for Trading (book code), FinRL for RL experiments | |
| LLM and agent research | RD-Agent, TradingAgents, AI Hedge Fund, FinGPT, FinRobot | Dexter, Kronos | research toys; none is evidence of an edge |
| Market data, US and global | OpenBB, yfinance, pandas-datareader, FinanceToolkit, FinanceDatabase | alpha_vantage, finnhub, Polygon and Twelve Data clients (free tiers are small) | |
| Filings | edgartools, sec-edgar-downloader | | SEC requires a declared user agent |
| Brokers | ib_async (Interactive Brokers; successor to ib_insync), alpaca-py (paper trading included), tastytrade | robin_stocks, Kite Connect (India), OpenAlgo (India), easytrader and ctpbee (China) | |
| Crypto data and execution | CCXT, Cryptofeed | ccapi (C++), python-binance, XChange (Java), Hyperliquid SDK | |
| Time-series storage | QuestDB, ArcticDB | tectonicdb | ArcticDB's licence is not plain MIT |
| Order book and matching | exchange-core (matching engine), limit-order-book, HFT-Orderbook | roq-api | for simulators and for learning the data structure |
| Indicators | TA-Lib, ta (pure pandas) | finta, stockstats, Tulip Indicators; TTR in R | |
| Prediction markets | Polymarket py-clob-client, poly_data, pmxt, prediction-market-analysis | poly-maker, Polymarket agents, a Nautilus-based prediction-market backtester | check that you may legally trade the venue where you live |
| On-chain and MEV research | Artemis, brontes, mev-inspect-rs, rbuilder, jito-solana, degenbot | | infrastructure to study; audit before running anything |
| Maps of the ecosystem | awesome-quant, awesome-systematic-trading, financial-machine-learning | | indexes, not systems |

How these map to the `hedge-fund-blueprint` builds: data store (QuestDB,
ArcticDB, or plain Parquet), backtester (NautilusTrader, HftBacktest, vectorbt),
risk and optimizer (skfolio, Riskfolio-Lib, cvxportfolio), execution (ib_async,
alpaca-py, CCXT), attribution (QuantStats, Alphalens Reloaded). Borrow the
plumbing; the gates still have to pass on your data.

## Full catalog

GitHub `owner/repo` for the 194 entries captured (the page reports 195), grouped as the directory groups them.

**Engines and frameworks.** StockSharp/StockSharp, Fincept-Corporation/FinceptTerminal,
OpenByteInc/QuantDinger, UFund-Me/Qbot, AlexWan/OsEngine,
coding-kitties/investing-algorithm-framework, visualHFT/VisualHFT (a viewer),
rburkholder/trade-frame, HKUDS/Vibe-Trading, nautechsystems/nautilus_trader,
QuantConnect/Lean, vnpy/vnpy, wondertrader/wondertrader, marketcalls/openalgo,
robcarver17/pysystemtrade, yutiansut/QUANTAXIS, c9s/bbgo, barter-rs/barter-rs,
gbeced/basana, Blankly-Finance/Blankly, kieran-mackle/AutoTrader,
tradingstrategy-ai/trading-strategy, tradingstrategy-ai/trade-executor.

**Live bots.** freqtrade/freqtrade, freqtrade/freqtrade-strategies,
iterativv/NostalgiaForInfinity, hummingbot/hummingbot, Drakkar-Software/OctoBot,
Drakkar-Software/OctoBot-Market-Making, jesse-ai/jesse, enarjord/passivbot,
Superalgos/Superalgos, Lumiwealth/lumibot, brndnmtthws/thetagang,
chrisleekr/binance-trading-bot, Open-Trader/opentrader, whittlem/pycryptobot,
CyberPunkMetalHead/Binance-volatility-trading-bot, shidenggui/easytrader,
ctpbee/ctpbee, ctubio/Krypto-trading-bot, purefinance/mmb,
michaelgrosner/tribeca (old), godzilla-foundation/godzilla-community.

**Backtesters.** quantopian/zipline (archived era), stefan-jansen/zipline-reloaded,
je-suis-tm/quant-trading, goldspanlabs/optopsy,
evan-kolberg/prediction-market-backtesting, philipodonnell/paperbroker,
polakowo/vectorbt, kernc/backtesting.py, mementum/backtrader, pmorissette/bt,
nkaz001/hftbacktest, edtechre/pybroker, fja05680/pinkfish, mhallsmoore/qstrader,
gbeced/pyalgotrade, ricequant/rqalpha, fasiondog/hikyuu, zvtvz/zvt,
enzoampil/fastquant, bbfamily/abu.

**Research and AI.** microsoft/qlib, microsoft/RD-Agent, AI4Finance-Foundation/FinRL,
AI4Finance-Foundation/FinGPT, AI4Finance-Foundation/FinRobot,
AI4Finance-Foundation/ElegantRL, AI4Finance-Foundation/FinRL-Meta,
tensortrade-org/tensortrade, AminHP/gym-anytrading, kismuz/btgym,
TauricResearch/TradingAgents, virattt/ai-hedge-fund, virattt/dexter,
shiyu-coder/Kronos, stefan-jansen/machine-learning-for-trading,
cuemacro/finmarketpy, sadighian/crypto-rl, alpacahq/example-hftish,
jamesmawm/High-Frequency-Trading-Model-with-IB, ZhuLinsen/daily_stock_analysis,
shashankvemuri/Finance, Jakeschincariol/day-trader-skill, myhhub/stock.

**Portfolio and analytics.** dcajasn/Riskfolio-Lib, robertmartin8/PyPortfolioOpt,
skfolio/skfolio, cvxgrp/cvxportfolio, ranaroussi/quantstats,
stefan-jansen/pyfolio-reloaded, stefan-jansen/empyrical-reloaded,
stefan-jansen/alphalens-reloaded, pmorissette/ffn, ssantoshp/Empyrial,
braverock/PerformanceAnalytics, braverock/quantstrat, braverock/blotter,
business-science/tidyquant.

**Pricing.** jasonstrimpel/volatility-trading, rgaveiga/optionlab,
Open-Lemma/options-implied-probability, lballabio/QuantLib, domokane/FinancePy,
vollib/py_vollib, attack68/rateslib, google/tf-quant-finance,
goldmansachs/gs-quant (some calls need a login).

**Data and connectors.** questdb/questdb, 0b01/tectonicdb, man-group/ArcticDB,
Crypto-toolbox/HFT-Orderbook, mansoor-mamnoon/limit-order-book,
exchange-core/exchange-core, roq-trading/roq-api, ccxt/ccxt, bmoscon/cryptofeed,
crypto-chassis/ccapi, sammchardy/python-binance, knowm/XChange,
hyperliquid-dex/hyperliquid-python-sdk, Polymarket/py-clob-client,
Jon-Becker/prediction-market-analysis, warproxxx/poly_data, pmxt-dev/pmxt,
londonstrategicedge/lse-data, tastyware/tastytrade, jmfernandes/robin_stocks,
alpacahq/alpaca-py, erdewit/ib_insync, ib-api-reloaded/ib_async,
zerodha/pykiteconnect, ranaroussi/yfinance, dpguthrie/yahooquery,
OpenBB-finance/OpenBB, pydata/pandas-datareader, cuemacro/findatapy,
dgunning/edgartools, jadchaar/sec-edgar-downloader, JerBouma/FinanceToolkit,
JerBouma/FinanceDatabase, RomelTorres/alpha_vantage,
Finnhub-Stock-API/finnhub-python, polygon-io/client-python,
twelvedata/twelvedata-python, akfamily/akshare, waditu/tushare,
simonlin1212/a-stock-data, Micro-sheep/efinance, joshuaulrich/quantmod (R),
JuliaQuant/MarketData.jl.

**Indicators.** TA-Lib/ta-lib-python, bukosabino/ta, peerchemist/finta,
jealous/stockstats, TulipCharts/tulipindicators, joshuaulrich/TTR (R).

**Prediction markets and on-chain.** Polymarket/agents, warproxxx/poly-maker,
paradigmxyz/artemis, SorellaLabs/brontes, flashbots/mev-inspect-rs,
flashbots/rbuilder, jito-foundation/jito-solana, BowTiedDevil/degenbot.

**Indexes.** wilsonfreitas/awesome-quant, paperswithbacktest/awesome-systematic-trading,
firmai/financial-machine-learning.

**The directory maintainer's own projects** (github.com/zostaff). Mostly Solana
memecoin and prediction-market tooling, several built around LLM agents:
chart-cult, quant-memcoins-researcher, ai-quant-researcher, grok-trading-desk,
grokbot-pumpfun, hft-pm, poly-arbitrage-bot, poly-trading-bot,
grok-claude-gpt-gemini-trading-desk, grok-agents, weather-predict-bot,
hft-elon-bot, zoolab, gromo, vice-grok-desk, curvegap, reverse-research-funds,
agent-arena, firstkiller, mevstreamer, pumpfunbots-reverse, bundlescan,
pumpghost, trading-bot. The directory describes several as paper-only or
read-only and several others as sending live on-chain orders (launch sniping,
bundled buys). Treat the second group as code to read, not to run: memecoin
launches are where most participants lose money, and the venue's and your
jurisdiction's rules apply to you, not to the repository.
