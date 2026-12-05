#!/usr/bin/env python
"""
Audit a Freqtrade backtest result against the checks in the validation skill.

    python scripts/validate.py user_data/backtest_results/xxx.zip
    python scripts/validate.py --latest oos-1h

Reports trades, gross/fees/net, fee share, per-trade edge vs round-trip cost,
annualised Sharpe, bootstrap CI on daily returns, and the deflated Sharpe ratio
given the number of trials actually run.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import zipfile
from math import exp, sqrt

import numpy as np
import pandas as pd
from scipy.stats import norm


def load(path: str) -> dict:
    with zipfile.ZipFile(path) as zf:
        member = next(n for n in zf.namelist() if n.endswith(".json") and "_config" not in n)
        data = json.loads(zf.read(member))
    return next(iter(data["strategy"].values()))


def latest(identifier: str) -> str:
    best = None
    for path in glob.glob("user_data/backtest_results/*.zip"):
        try:
            with zipfile.ZipFile(path) as zf:
                member = next(n for n in zf.namelist() if n.endswith(".json") and "_config" not in n)
                data = json.loads(zf.read(member))
            payload = next(iter(data["strategy"].values()))
            if payload.get("freqai_identifier") != identifier:
                continue
            if not payload.get("total_trades"):
                continue
            if best is None or os.path.getmtime(path) > best[0]:
                best = (os.path.getmtime(path), path)
        except Exception:
            continue
    if not best:
        raise SystemExit(f"no result for {identifier}")
    return best[1]


def daily_returns(trades: pd.DataFrame, start: str, end: str, balance: float) -> pd.Series:
    frame = trades.copy()
    frame["close_date"] = pd.to_datetime(frame["close_timestamp"], unit="ms", utc=True).dt.normalize()
    pnl = frame.groupby("close_date")["profit_abs"].sum()
    index = pd.date_range(pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC"), freq="D")
    series = pnl.reindex(index).fillna(0.0) / balance
    return series


def deflated_sharpe(sr: float, n_obs: int, n_trials: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Bailey & Lopez de Prado. All Sharpe inputs per observation (daily)."""
    if n_trials <= 1:
        e_max = 0.0
    else:
        e_max = (1 - 0.5772) * norm.ppf(1 - 1 / n_trials) + 0.5772 * norm.ppf(
            1 - 1 / (n_trials * exp(1))
        )
    var_sr = (1 - skew * sr + (kurt - 1) / 4 * sr**2) / max(n_obs - 1, 1)
    return float(norm.cdf((sr - e_max * sqrt(var_sr)) / sqrt(var_sr)))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("result", nargs="?", help="result zip path")
    parser.add_argument("--latest", metavar="IDENTIFIER", help="use newest result for identifier")
    parser.add_argument("--trials", type=int, default=None, help="trials run (default: count result zips)")
    args = parser.parse_args()

    path = latest(args.latest) if args.latest else args.result
    if not path:
        raise SystemExit("give a result zip or --latest IDENTIFIER")

    payload = load(path)
    trades = pd.DataFrame(payload["trades"])
    balance = payload.get("starting_balance") or 1000.0

    fees = ((trades["fee_open"] + trades["fee_close"]) * trades["stake_amount"]).sum()
    gross = trades["profit_abs"].sum() + fees
    net = trades["profit_abs"].sum()
    stake = trades["stake_amount"].mean()
    edge_bps = gross / (len(trades) * stake) * 1e4
    round_trip_bps = (trades["fee_open"] + trades["fee_close"]).mean() * 1e4

    returns = daily_returns(trades, payload["backtest_start"], payload["backtest_end"], balance)
    sr_daily = returns.mean() / returns.std(ddof=1) if returns.std(ddof=1) > 0 else 0.0
    sr_annual = sr_daily * math.sqrt(365)

    rng = np.random.default_rng(0)
    boot = np.array(
        [rng.choice(returns.values, len(returns), replace=True).mean() for _ in range(5000)]
    )
    lo, hi = np.percentile(boot, [2.5, 97.5])

    trials = args.trials if args.trials is not None else len(glob.glob("user_data/backtest_results/*.zip"))
    dsr = deflated_sharpe(
        sr_daily,
        len(returns),
        trials,
        skew=float(returns.skew()),
        kurt=float(returns.kurt() + 3.0),
    )

    print(f"file             {os.path.basename(path)}")
    print(f"identifier       {payload.get('freqai_identifier')}  model {payload.get('freqaimodel')}")
    print(f"period           {payload['backtest_start'][:10]} .. {payload['backtest_end'][:10]}")
    print(f"trades           {len(trades)}")
    print(f"gross            {gross:+.2f}")
    print(f"fees             {fees:.2f}   ({fees / gross:.0%} of gross)" if gross > 0 else f"fees             {fees:.2f}")
    print(f"net              {net:+.2f}   ({payload['profit_total'] * 100:+.2f}%)")
    print(f"edge / trade     {edge_bps:.1f} bps   round trip {round_trip_bps:.1f} bps   ratio {edge_bps / round_trip_bps:.2f}x")
    print(f"profit factor    {payload.get('profit_factor'):.2f}")
    print(f"max drawdown     {payload.get('max_drawdown_account', 0) * 100:.2f}%")
    print(f"sharpe (annual)  {sr_annual:.2f}   (daily {sr_daily:.4f})")
    print(f"bootstrap mean   [{lo:+.5f}, {hi:+.5f}] daily   {'STRADDLES ZERO' if lo < 0 < hi else 'excludes zero'}")
    print(f"trials (N)       {trials}")
    print(f"deflated sharpe  {dsr:.3f}   {'convincing' if dsr > 0.95 else 'marginal' if dsr > 0.90 else 'not evidence after search'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
