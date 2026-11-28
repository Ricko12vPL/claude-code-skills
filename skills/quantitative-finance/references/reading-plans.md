# Reading plans

What to learn, in what order, for a given goal. Built from the hft.md quant
shelf (hft.md/books/llms): 216 free, officially hosted books, a map of about 390
concepts with prerequisites, and 30 goal plans.

Contents: how to use the shelf, the core sequence, plans by goal, the books.

## How to use it

- The live index is `https://hft.md/quant-books/llms.txt`. Each plan step names a
  concept, a book and a page range; per-book maps are at
  `https://hft.md/quant-books/books/<book-id>.md`. Read the listed section from
  the book's official link, not the whole book.
- That index is built by algorithm, with no human or AI summary. Its concept
  order is sound; some of its book-to-concept matches are keyword accidents
  (a "Greeks" step pointing at a chapter on square roots, "swaps" at multilinear
  forms). Check that a section is about the concept before assigning it. The
  plans below keep its ordering and choose the books by hand from the same shelf.
- Teach, code, test, move on: explain the idea, implement it small, check it on
  synthetic data where the answer is known, then apply it to real data.
- Credit authors, link to the official copy, and do not reproduce book text.
  The books are free to read; they are not free to copy.

## The core sequence

Almost every goal needs the same spine. Skipping it is why later material
feels like recipes.

1. Probability: random variables, expectation, variance, conditional
   probability, law of large numbers (Blitzstein and Hwang; Grinstead and Snell).
2. Linear algebra: eigenvalues, covariance, PCA (Boyd and Vandenberghe,
   *Introduction to Applied Linear Algebra*; Margalit and Rabinoff).
3. Statistics: maximum likelihood, hypothesis tests, confidence intervals,
   multiple testing, bootstrap (Gelman, Hill and Vehtari; Efron and Hastie).
4. Regression, then regularisation (Murphy, *Probabilistic Machine Learning: An
   Introduction*; James et al., *An Introduction to Statistical Learning*).
5. Time series: stationarity, autocorrelation, AR and MA models, unit roots
   (Sheppard, *Financial Econometrics Notes*; Hyndman and Athanasopoulos).
6. Convex optimisation (Boyd and Vandenberghe, *Convex Optimization*).
7. Stochastic processes when derivatives or microstructure are the goal:
   martingales, Brownian motion, Ito's lemma (Lawler, *Stochastic Calculus*).

## Plans by goal

Concept order left to right. Books are from the shelf; "this skill" points to
the reference file with working code.

| Goal | Concept path | Read | This skill |
|---|---|---|---|
| Backtesting engine | backtesting, overfitting, cross-validation, bootstrap, transaction costs, multiple testing, Sharpe, drawdown | Palomar, *Portfolio Optimization* ch. 8; Hasbrouck, *Securities Trading* ch. 16 | `backtesting.md` |
| Alpha and signal research | hypothesis testing, regression, PCA, factor models, ridge, shrinkage, multiple testing | Kelly and Xiu, *Financial Machine Learning*; Coqueret and Guida, *Machine Learning for Factor Investing* | `backtesting.md`, `filters-and-regimes.md` |
| Statistical arbitrage, pairs | time series, unit root, cointegration, Ornstein-Uhlenbeck, Kalman filter, transaction costs | Sheppard (cointegration); Labbe, *Kalman and Bayesian Filters in Python* | `statistics.md`, `filters-and-regimes.md` |
| Mean reversion | stationarity, AR models, unit root, half-life, OU process | Sheppard; Holmes et al., *Applied Time Series Analysis* | `statistics.md` |
| Momentum and trend | returns, autocorrelation, volatility targeting, costs, drawdown | Kelly and Xiu; Frey et al., *Tidy Finance with Python* | `backtesting.md` |
| Factor investing | CAPM, value and momentum sorts, factor models, portfolio construction | *Tidy Finance*; Coqueret and Guida; Soderlind, *Empirical Asset Pricing* | `portfolio-and-risk.md` |
| ML alpha model | regression, regularisation, trees and boosting, feature selection, cross-validation, overfitting, multiple testing | Kelly and Xiu; Hastie et al., *The Elements of Statistical Learning*; Kuhn and Johnson, *Feature Engineering and Selection* | `machine-learning` skill |
| Deep learning model | gradient descent, networks, recurrent nets, transformers, generalisation | Zhang et al., *Dive into Deep Learning*; Fleuret, *The Little Book of Deep Learning* | `machine-learning` skill |
| Reinforcement learning agent | dynamic programming, MDPs, bandits, TD learning, policy gradient | Rao and Jelvis, *Foundations of RL with Applications in Finance*; Sutton and Barto | none; start with execution, not alpha |
| Forecasting | regression, exponential smoothing, ARIMA, state space, cross-validation | Hyndman and Athanasopoulos, *Forecasting: Principles and Practice*; Diebold | `statistics.md` |
| Regime detection | mixture models, hidden Markov models, EM, Kalman filter, changepoints | Bishop, *Pattern Recognition and Machine Learning* ch. 13; Sarkka and Svensson | `filters-and-regimes.md` |
| Bayesian model | Bayes' theorem, priors, posterior, MCMC, hierarchical models | Johnson et al., *Bayes Rules!*; Gelman et al., *Bayesian Data Analysis* | none |
| Causal analysis of signals | potential outcomes, confounding, DAGs, instruments, panel data, difference-in-differences | Cunningham, *Causal Inference: The Mixtape*; Hernan and Robins | `filters-and-regimes.md` |
| Volatility | variance, ARCH and GARCH, realized variance, heavy tails, implied volatility | Sheppard (volatility chapters) | `volatility-and-options.md`, `statistics.md` |
| Option pricing | Ito's lemma, risk-neutral measure, Black-Scholes, binomial trees, finite differences, Monte Carlo | Lawler; Forsyth, *Computational Finance Without Agonizing Pain*; Odegaard, *Financial Numerical Recipes* | `volatility-and-options.md` |
| Options trading and hedging | Greeks, delta hedging, implied volatility, stochastic volatility, costs | Forsyth (delta hedging); Schumacher, *Introduction to Financial Derivatives* | `volatility-and-options.md` |
| Portfolio optimizer | covariance, shrinkage, mean-variance, risk parity, Black-Litterman, convex optimisation | Palomar; Boyd and Vandenberghe | `portfolio-and-risk.md` |
| Risk engine | variance, heavy tails, VaR, expected shortfall, copulas, stress tests, drawdown | Sheppard (risk chapters); Palomar ch. 10 | `portfolio-and-risk.md` |
| Position sizing | expectation, gambler's ruin, Kelly, utility, volatility targeting | Grinstead and Snell; Palomar ch. 7 | `portfolio-and-risk.md` |
| Optimal execution | limit order book, spread, impact, dynamic programming, optimal control | Hasbrouck; Rao and Jelvis (order-book chapter) | `execution.md` |
| Market making | order book, adverse selection, inventory risk, Poisson arrivals, Avellaneda-Stoikov | Hasbrouck ch. 4, 9, 13; Rao and Jelvis; Durrett, *Essentials of Stochastic Processes* ch. 2 | `market-making.md` |
| High-frequency system | venues, order types, fees and rebates, tick size, auctions, point processes | Hasbrouck, the whole book | `market-making.md`, `execution.md` |
| Market simulator | Brownian motion, SDEs, Euler-Maruyama, Poisson processes, variance reduction | Sarkka and Solin, *Applied Stochastic Differential Equations*; Owen, *Monte Carlo* | `market-making.md` |
| Crypto bot | the momentum, market-making and risk paths, plus venue mechanics | as above; exchange documentation for fees, funding and liquidation rules | `open-source-stack.md` |
| FX model | returns, interest rates, vector autoregression, volatility | Sheppard; Odegaard (term structure) | `statistics.md` |
| Fixed income | bond pricing, term structure, PCA of the curve, short-rate models | Odegaard; Privault, *Interest Rate Derivatives* | none |
| Credit risk | logistic regression, Poisson default arrival, copulas, expected shortfall | Murphy (logistic regression); Sheppard (copulas) | none |
| Quant stack in Python | Python, NumPy, pandas, cleaning, plotting, then regression and Monte Carlo | McKinney, *Python for Data Analysis*; Sheppard, *Introduction to Python for Econometrics* | `python-programming` skill |
| Interview preparation | combinatorics, conditional probability, expectation puzzles, Markov chains, martingales, Brownian motion | Blitzstein and Hwang; Winkler, *Mathematical Puzzles*; Conroy, *A Collection of Dice Problems* | none |
| Foundations | the core sequence above | as listed there | all |

Reinforcement learning for trading deserves its warning: the reward is tiny and
noisy, the environment is not stationary, and a simulator that omits impact
teaches the agent to exploit the omission. Execution, where the simulator can
be made faithful, is the application that works.

## The books most plans lean on

All free to read at the official link given in the hft.md index.

| Book | Use for |
|---|---|
| Hasbrouck, *Securities Trading: Principles and Procedures* | how markets work: order books, dealers, auctions, private information, costs, HFT |
| Sheppard, *Financial Econometrics Notes* | time series, volatility, cointegration, risk measures, copulas |
| Palomar, *Portfolio Optimization: Theory and Application* | portfolio construction, backtesting dangers, risk measures |
| Kelly and Xiu, *Financial Machine Learning* | what ML does and does not add to return prediction |
| Coqueret and Guida, *Machine Learning for Factor Investing* | ML on stock characteristics, end to end |
| Frey, Scheuch, Voigt and Weiss, *Tidy Finance with Python* | empirical finance done reproducibly |
| Rao and Jelvis, *Foundations of Reinforcement Learning with Applications in Finance* | dynamic programming, order-book trading, execution |
| Lawler, *Stochastic Calculus: An Introduction with Applications* | martingales, Brownian motion, Ito |
| Forsyth, *An Introduction to Computational Finance Without Agonizing Pain* | pricing and hedging numerically |
| Boyd and Vandenberghe, *Convex Optimization* | what an optimizer can and cannot guarantee |
| Murphy, *Probabilistic Machine Learning* (both volumes) | regression through variational inference |
| Hernan and Robins, *Causal Inference: What If*; Cunningham, *The Mixtape* | telling a signal from a confounder |
| Labbe, *Kalman and Bayesian Filters in Python* | filtering, hands-on |
| Hastie, Tibshirani and Friedman, *The Elements of Statistical Learning* | the statistical view of ML |
