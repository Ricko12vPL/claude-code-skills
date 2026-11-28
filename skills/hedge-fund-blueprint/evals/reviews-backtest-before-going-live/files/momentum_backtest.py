"""Momentum strategy backtest on S&P 500 names."""
import numpy as np
import pandas as pd
import yfinance as yf

# current index members
tickers = pd.read_html("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies")[0]["Symbol"].tolist()
prices = yf.download(tickers, start="2012-01-01", end="2024-12-31", auto_adjust=True)["Close"]
returns = prices.pct_change()

# 20-day momentum, standardised
momentum = prices / prices.shift(20) - 1
zscore = (momentum - momentum.mean()) / momentum.std()

# long the top decile, short the bottom decile, rebalance daily
rank = zscore.rank(axis=1, pct=True)
weights = (rank > 0.9).astype(float) - (rank < 0.1).astype(float)
weights = weights.div(weights.abs().sum(axis=1), axis=0)

strategy = (weights * returns).sum(axis=1)

# pick the best lookback
best = max(range(5, 120, 5), key=lambda n: ((prices / prices.shift(n) - 1).rank(axis=1, pct=True).gt(0.9) * returns).sum(axis=1).mean())
print("best lookback", best)

sharpe = strategy.mean() / strategy.std() * np.sqrt(252)
print(f"Sharpe: {sharpe:.2f}")          # prints Sharpe: 4.13
print(f"Annual return: {strategy.mean() * 252:.1%}")
