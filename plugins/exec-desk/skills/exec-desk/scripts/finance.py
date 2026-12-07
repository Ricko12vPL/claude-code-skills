#!/usr/bin/env python3
"""Small finance calculators for the CFO role. Inputs are yours; nothing is assumed."""
import argparse, json, sys, math


def runway(cash, monthly_burn, monthly_revenue=0.0, revenue_growth=0.0, horizon=120):
    """Months until cash runs out. Burn is gross monthly spend; revenue offsets it."""
    if cash < 0 or monthly_burn < 0 or monthly_revenue < 0:
        raise ValueError("cash, burn and revenue must be non-negative")
    if revenue_growth <= -1:
        raise ValueError("revenue growth must be greater than -1")
    simple = None if monthly_burn - monthly_revenue <= 0 else cash / (monthly_burn - monthly_revenue)
    balance, revenue, months = cash, monthly_revenue, 0
    while months < horizon:
        balance += revenue - monthly_burn
        if balance < 0:
            break
        months += 1
        revenue *= 1 + revenue_growth
    return {"months_flat": None if simple is None else round(simple, 1),
            "months_with_growth": months if months < horizon else None,
            "reaches_horizon": months >= horizon, "horizon_months": horizon,
            "net_burn_now": round(monthly_burn - monthly_revenue, 2)}


def unit_economics(arpa, gross_margin, churn_monthly, cac):
    """Lifetime value, LTV to CAC and payback for a subscription customer."""
    if not 0 < gross_margin <= 1:
        raise ValueError("gross margin is a fraction between 0 and 1")
    if not 0 < churn_monthly <= 1:
        raise ValueError("monthly churn is a fraction between 0 and 1")
    if arpa <= 0 or cac < 0:
        raise ValueError("arpa must be positive and cac non-negative")
    margin_per_month = arpa * gross_margin
    ltv = margin_per_month / churn_monthly
    return {"ltv": round(ltv, 2), "ltv_to_cac": None if cac == 0 else round(ltv / cac, 2),
            "payback_months": round(cac / margin_per_month, 1),
            "expected_lifetime_months": round(1 / churn_monthly, 1)}


def dupont(net_income, revenue, assets, equity):
    """Return on equity split into margin, asset turnover and leverage."""
    if revenue <= 0 or assets <= 0 or equity <= 0:
        raise ValueError("revenue, assets and equity must be positive")
    margin, turnover, leverage = net_income / revenue, revenue / assets, assets / equity
    return {"net_margin": round(margin, 4), "asset_turnover": round(turnover, 4),
            "leverage": round(leverage, 4), "return_on_assets": round(margin * turnover, 4),
            "return_on_equity": round(margin * turnover * leverage, 4)}


def breakeven(fixed_costs, price, variable_cost):
    """Units needed to cover fixed costs."""
    if price <= 0:
        raise ValueError("price must be positive")
    if price <= variable_cost:
        raise ValueError("price must exceed variable cost per unit")
    if fixed_costs < 0:
        raise ValueError("fixed costs must be non-negative")
    units = fixed_costs / (price - variable_cost)
    return {"units": round(units, 1), "revenue": round(units * price, 2),
            "contribution_margin": round((price - variable_cost) / price, 4)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("runway")
    r.add_argument("--cash", type=float, required=True)
    r.add_argument("--monthly-burn", type=float, required=True)
    r.add_argument("--monthly-revenue", type=float, default=0.0)
    r.add_argument("--revenue-growth", type=float, default=0.0, help="monthly, as a fraction")
    u = sub.add_parser("unit")
    for name in ("arpa", "gross-margin", "churn-monthly", "cac"):
        u.add_argument("--" + name, type=float, required=True)
    d = sub.add_parser("dupont")
    for name in ("net-income", "revenue", "assets", "equity"):
        d.add_argument("--" + name, type=float, required=True)
    b = sub.add_parser("breakeven")
    for name in ("fixed-costs", "price", "variable-cost"):
        b.add_argument("--" + name, type=float, required=True)
    a = ap.parse_args(argv)
    try:
        if not all(math.isfinite(v) for v in vars(a).values() if isinstance(v, float)):
            raise ValueError("every input must be a finite number")
        if a.cmd == "runway":
            out = runway(a.cash, a.monthly_burn, a.monthly_revenue, a.revenue_growth)
        elif a.cmd == "unit":
            out = unit_economics(a.arpa, a.gross_margin, a.churn_monthly, a.cac)
        elif a.cmd == "dupont":
            out = dupont(a.net_income, a.revenue, a.assets, a.equity)
        else:
            out = breakeven(a.fixed_costs, a.price, a.variable_cost)
        if not all(math.isfinite(v) for v in out.values() if isinstance(v, float)):
            raise ValueError("the result is not a finite number; check the size of the inputs")
    except (ValueError, OverflowError, ZeroDivisionError) as err:
        print(json.dumps({"error": str(err)}))
        return 2
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
