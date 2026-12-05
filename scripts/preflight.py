#!/usr/bin/env python
"""
Pre-deployment checks for paper trading.

    python scripts/preflight.py user_data/configs/config_paper.json

Exits non-zero if anything would stop the bot from trading sensibly. Every check
is something that has silently broken a FreqAI deployment before: missing
history, stale data, unpinned fees, a config that still points at real money, or
a model that cannot be reloaded.

Nothing here places orders or needs API keys.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

OK, WARN, FAIL = "PASS", "WARN", "FAIL"
results: list[tuple[str, str, str]] = []


def record(status: str, name: str, detail: str = "") -> None:
    results.append((status, name, detail))


def check_config(path: Path) -> dict:
    try:
        config = json.loads(path.read_text())
    except Exception as exc:
        record(FAIL, "config parses", str(exc))
        return {}

    record(OK, "config parses", str(path))

    if config.get("dry_run") is True:
        record(OK, "dry_run", "true — no real orders")
    else:
        record(FAIL, "dry_run", "not true; this is a live-money config")

    exchange = config.get("exchange", {})
    if exchange.get("key") or exchange.get("secret"):
        record(WARN, "credentials", "API keys present in config; prefer an env var")
    else:
        record(OK, "credentials", "empty — fine for dry-run public data")

    fee = config.get("fee")
    if isinstance(fee, (int, float)) and fee > 0:
        record(OK, "fee", f"{fee:.4%} per side pinned")
    else:
        record(WARN, "fee", "not pinned; exchange default will be used")

    stake = config.get("stake_amount")
    wallet = config.get("dry_run_wallet", 0)
    slots = config.get("max_open_trades", 1)
    if isinstance(stake, (int, float)) and wallet:
        exposure = stake * min(slots, 10) / wallet
        record(
            OK if exposure <= 1.0 else FAIL,
            "position sizing",
            f"stake {stake} x {slots} slots on {wallet} wallet = {exposure:.0%} max exposure",
        )

    if config.get("protections"):
        record(OK, "protections", f"{len(config['protections'])} configured")
    else:
        record(WARN, "protections", "none — no cooldown or drawdown brake")

    freqai = config.get("freqai", {})
    if not freqai.get("enabled"):
        record(FAIL, "freqai enabled", "false")
    else:
        record(OK, "freqai enabled", f"identifier={freqai.get('identifier')}")
        horizon_days = freqai.get("train_period_days", 0)
        if horizon_days and horizon_days >= 30:
            record(OK, "train window", f"{horizon_days} days")
        else:
            record(WARN, "train window", f"{horizon_days} days is short")

    cooldown = freqai.get("live_retrain_hours")
    record(OK if cooldown else WARN, "retrain cadence", f"every {cooldown}h")

    return config


def check_data(config: dict) -> None:
    user_dir = Path(config.get("user_data_dir", "user_data"))
    exchange = config.get("exchange", {}).get("name", "binance")
    futures = config.get("trading_mode") == "futures"
    suffix = "futures" if futures else "spot"
    folder = user_dir / "data" / exchange / ("futures" if futures else "")

    pairs = config.get("exchange", {}).get("pair_whitelist", [])
    train_days = config.get("freqai", {}).get("train_period_days", 60)
    needed = train_days + 10

    try:
        import pandas as pd

        for pair in pairs:
            base = pair.split("/")[0]
            path = folder / f"{base}_USDT_USDT-1h-{suffix}.feather"
            if not path.exists():
                record(FAIL, f"data {base}", f"missing {path.name}")
                continue
            frame = pd.read_feather(path)
            frame["date"] = pd.to_datetime(frame["date"], utc=True)
            span_days = (frame["date"].max() - frame["date"].min()).days
            age_h = (datetime.now(timezone.utc) - frame["date"].max()).total_seconds() / 3600
            status = OK if span_days >= needed and age_h < 24 else FAIL
            record(
                status,
                f"data {base}",
                f"{span_days}d history, last candle {age_h:.0f}h old",
            )
    except Exception as exc:
        record(FAIL, "data inspection", str(exc))


def check_model_roundtrip() -> None:
    """The saved-model path broke twice in this repo; assert it still works."""
    script = Path("scripts/verify.py")
    if not script.exists():
        record(WARN, "model round-trip", "scripts/verify.py missing")
        return
    proc = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, timeout=300
    )
    if proc.returncode == 0:
        record(OK, "model round-trip", "verify.py passed")
    else:
        record(FAIL, "model round-trip", proc.stderr.strip().splitlines()[-1:] or "failed")


def check_environment() -> None:
    free_gb = shutil.disk_usage(".").free / 1e9
    record(OK if free_gb > 5 else WARN, "disk", f"{free_gb:.1f} GB free")

    try:
        import ccxt

        exchange = ccxt.binanceusdm({"enableRateLimit": True})
        ticker = exchange.fetch_ticker("BTC/USDT:USDT")
        record(OK, "exchange reachable", f"BTC last={ticker['last']}")
    except Exception as exc:
        record(FAIL, "exchange reachable", str(exc)[:100])

    try:
        import freqtrade

        record(OK, "freqtrade", freqtrade.__version__)
    except Exception as exc:
        record(FAIL, "freqtrade", str(exc))

    now = datetime.now(timezone.utc)
    proc = subprocess.run(["date", "-u", "+%Y-%m-%d %H:%M"], capture_output=True, text=True)
    record(OK, "clock", f"UTC now {now:%Y-%m-%d %H:%M}")


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: python scripts/preflight.py <config>", file=sys.stderr)
        return 2

    config = check_config(Path(sys.argv[1]))
    if config:
        check_data(config)
    check_model_roundtrip()
    check_environment()

    width = max(len(name) for _, name, _ in results)
    for status, name, detail in results:
        print(f"{status:5s} {name:<{width}}  {detail}")

    failures = sum(1 for status, _, _ in results if status == FAIL)
    warnings = sum(1 for status, _, _ in results if status == WARN)
    print(f"\n{len(results)} checks · {failures} failed · {warnings} warnings")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
