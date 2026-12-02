#!/usr/bin/env python
"""
Summarise a Freqtrade backtest result.

    python scripts/analyze.py                       # newest result
    python scripts/analyze.py path/to/result.zip

Freqtrade stores results as `.zip` containing the result JSON plus the source
strategy and wallet curve. Prints headline statistics, a monthly breakdown, and
per-pair / direction / exit-reason splits.
"""

from __future__ import annotations

import argparse
import io
import json
import zipfile
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("user_data/backtest_results")


def newest_result() -> Path:
    candidates = [
        p
        for p in RESULTS_DIR.iterdir()
        if p.suffix in {".zip", ".json"}
        and not p.name.startswith(".")
        and not p.name.endswith(".meta.json")
    ]
    if not candidates:
        raise SystemExit(f"No backtest results found in {RESULTS_DIR}/")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def load(path: Path) -> tuple[dict, str, pd.DataFrame]:
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            member = next(
                n for n in zf.namelist() if n.endswith(".json") and "_config" not in n
            )
            data = json.loads(zf.read(member))
    else:
        data = json.loads(path.read_text())

    strategies = data.get("strategy", {})
    if not strategies:
        raise SystemExit(f"No strategy results in {path}")
    name, payload = next(iter(strategies.items()))

    trades = payload.get("trades") or []
    df = pd.DataFrame(trades)
    if not df.empty:
        # Freqtrade emits millisecond epoch values. Detect rather than assume so
        # this keeps working if the format ever changes back.
        unit = "ms" if df["close_timestamp"].max() > 1e11 else "s"
        df["open_date"] = pd.to_datetime(df["open_timestamp"], unit=unit, utc=True)
        df["close_date"] = pd.to_datetime(df["close_timestamp"], unit=unit, utc=True)
        df["month"] = df["close_date"].dt.strftime("%Y-%m")
    return payload, name, df


def headline(payload: dict) -> None:
    def g(key: str, digits: int = 2) -> str:
        value = payload.get(key)
        if isinstance(value, float):
            return f"{value:.{digits}f}"
        return str(value)

    rows = [
        ("timerange", f"{payload.get('backtest_start', '?')} .. {payload.get('backtest_end', '?')}"),
        ("model", payload.get("freqaimodel")),
        ("trades", payload.get("total_trades")),
        ("trades/day", g("trades_per_day")),
        ("win rate", f"{payload.get('winrate', 0) * 100:.1f}%"),
        ("total profit", f"{payload.get('profit_total_abs', 0):+.2f} "
                         f"({payload.get('profit_total', 0) * 100:+.2f}%)"),
        ("profit factor", g("profit_factor")),
        ("expectancy", g("expectancy")),
        ("sharpe / sortino", f"{g('sharpe')} / {g('sortino')}"),
        ("calmar / sqn", f"{g('calmar')} / {g('sqn')}"),
        ("max drawdown", f"{payload.get('max_drawdown_account', 0) * 100:.2f}%"),
        ("market change", f"{payload.get('market_change', 0) * 100:+.2f}%"),
        ("long / short", f"{payload.get('profit_total_long', 0) * 100:+.2f}% / "
                         f"{payload.get('profit_total_short', 0) * 100:+.2f}%"),
    ]
    for label, value in rows:
        print(f"{label:<18} {value}")


def breakdown(df: pd.DataFrame) -> None:
    if df.empty:
        print("\nno trades")
        return

    def agg(group):
        return group.agg(
            trades=("profit_abs", "size"),
            profit=("profit_abs", "sum"),
            avg_pct=("profit_ratio", lambda s: s.mean() * 100),
            win_rate=("profit_ratio", lambda s: (s > 0).mean() * 100),
        )

    print("\nby month")
    print(agg(df.groupby("month")).round(2).to_string())

    print("\nby pair")
    print(agg(df.groupby("pair")).round(2).to_string())

    if "is_short" in df:
        print("\nby direction")
        direction = df["is_short"].map({True: "short", False: "long"})
        print(agg(df.groupby(direction)).round(2).to_string())

    if "exit_reason" in df:
        print("\nby exit reason")
        print(agg(df.groupby("exit_reason")).round(2).to_string())


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarise a backtest result.")
    parser.add_argument("result", nargs="?", help="path to a backtest result .zip")
    args = parser.parse_args()

    path = Path(args.result) if args.result else newest_result()
    payload, strategy, df = load(path)

    print(f"strategy: {strategy}")
    print(f"file:     {path}\n")
    headline(payload)
    breakdown(df)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
