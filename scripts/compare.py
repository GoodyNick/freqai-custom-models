#!/usr/bin/env python
"""
Compare the latest backtest result for each FreqAI identifier.

    python scripts/compare.py                  # all identifiers
    python scripts/compare.py oos-1h multi-1h  # only these

Reports gross profit before fees alongside net, because fee drag has repeatedly
been the difference between a positive and a flat result in this repo.
"""

from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

RESULTS_DIR = Path("user_data/backtest_results")


def result_files() -> list[Path]:
    return [
        p
        for p in RESULTS_DIR.iterdir()
        if p.suffix == ".zip" and not p.name.startswith(".")
    ]


def load_payload(path: Path) -> dict | None:
    try:
        with zipfile.ZipFile(path) as zf:
            member = next(
                n for n in zf.namelist() if n.endswith(".json") and "_config" not in n
            )
            data = json.loads(zf.read(member))
    except Exception:
        return None
    strategies = data.get("strategy", {})
    if not strategies:
        return None
    _, payload = next(iter(strategies.items()))
    return payload


def summarise(path: Path, payload: dict) -> dict:
    trades = payload.get("trades") or []
    frame = pd.DataFrame(trades)
    fees = (
        ((frame["fee_open"] + frame["fee_close"]) * frame["stake_amount"]).sum()
        if not frame.empty
        else 0.0
    )
    gross = (frame["profit_abs"].sum() + fees) if not frame.empty else 0.0

    return {
        "id": payload.get("freqai_identifier"),
        "model": payload.get("freqaimodel"),
        "from": (payload.get("backtest_start") or "")[:10],
        "to": (payload.get("backtest_end") or "")[:10],
        "trades": payload.get("total_trades", 0),
        "net%": round((payload.get("profit_total") or 0) * 100, 2),
        "gross": round(float(gross), 2),
        "fees": round(float(fees), 2),
        "fee_share": (round(100 * fees / gross) if gross > 0 else None),
        "PF": round(payload.get("profit_factor") or 0, 2),
        "SQN": round(payload.get("sqn") or 0, 2),
        "p": round(payload.get("p_value") or 1, 3),
        "DD%": round((payload.get("max_drawdown_account") or 0) * 100, 2),
        "mkt%": round((payload.get("market_change") or 0) * 100, 2),
    }


def main() -> int:
    wanted = set(sys.argv[1:])

    latest: dict[str, tuple[float, Path, dict]] = {}
    for path in result_files():
        payload = load_payload(path)
        if not payload or not payload.get("total_trades"):
            continue
        ident = payload.get("freqai_identifier") or "?"
        if wanted and ident not in wanted:
            continue
        mtime = path.stat().st_mtime
        if ident not in latest or mtime > latest[ident][0]:
            latest[ident] = (mtime, path, payload)

    if not latest:
        print("no matching results")
        return 1

    rows = [summarise(path, payload) for _, path, payload in latest.values()]
    frame = pd.DataFrame(rows).sort_values("net%", ascending=False)
    pd.set_option("display.width", 220)
    print(frame.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
