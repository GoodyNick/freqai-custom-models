#!/usr/bin/env python
"""
One-glance health check for a running paper bot.

    python scripts/health.py
    python scripts/health.py --db user_data/tradesv3.dryrun.sqlite --log user_data/logs/paper.log

Reads the dry-run database and the log file. Does not touch the running process.
Exit code 0 when the bot looks healthy, 1 when something is clearly wrong.
"""

from __future__ import annotations

import argparse
import sqlite3
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


def process_running() -> tuple[bool, str]:
    proc = subprocess.run(["pgrep", "-af", "freqtrade trade"], capture_output=True, text=True)
    lines = [ln for ln in proc.stdout.splitlines() if "pgrep" not in ln]
    return bool(lines), (lines[0][:110] if lines else "not running")


def log_age_minutes(path: Path) -> float | None:
    if not path.exists():
        return None
    return (time.time() - path.stat().st_mtime) / 60


def recent_errors(path: Path, limit: int = 5) -> list[str]:
    if not path.exists():
        return []
    try:
        lines = path.read_text(errors="ignore").splitlines()[-400:]
    except Exception:
        return []
    bad = [ln for ln in lines if " ERROR " in ln or "Traceback" in ln]
    return bad[-limit:]


def db_summary(path: Path) -> dict:
    if not path.exists():
        return {"exists": False}
    try:
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        cur = con.cursor()
        cur.execute("select count(*) from trades where is_open=1")
        open_trades = cur.fetchone()[0]
        cur.execute("select count(*) from trades where is_open=0")
        closed = cur.fetchone()[0]
        cur.execute("select coalesce(sum(close_profit_abs),0) from trades where is_open=0")
        realised = cur.fetchone()[0] or 0.0
        cur.execute("select coalesce(max(open_date),'') from trades")
        newest = cur.fetchone()[0]
        con.close()
        return {
            "exists": True,
            "open_trades": open_trades,
            "closed_trades": closed,
            "realised": float(realised),
            "newest_trade": newest,
        }
    except Exception as exc:
        return {"exists": True, "error": str(exc)}


def newest_model(user_dir: Path, identifier: str) -> str:
    folder = user_dir / "models" / identifier
    if not folder.exists():
        return "none"
    stamps = [p.stat().st_mtime for p in folder.rglob("*.zip")] or [
        p.stat().st_mtime for p in folder.rglob("*.json")
    ]
    if not stamps:
        return "none"
    age_h = (time.time() - max(stamps)) / 3600
    return f"last saved {age_h:.1f}h ago"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", default="user_data/tradesv3.dryrun.sqlite")
    parser.add_argument("--log", default="user_data/logs/paper.log")
    parser.add_argument("--identifier", default="paper-tcn")
    parser.add_argument("--user-dir", default="user_data")
    args = parser.parse_args()

    db_path, log_path, user_dir = Path(args.db), Path(args.log), Path(args.user_dir)
    problems = 0

    running, detail = process_running()
    print(f"process      {'running' if running else 'NOT RUNNING'}  {detail}")
    problems += 0 if running else 1

    age = log_age_minutes(log_path)
    if age is None:
        print(f"log          missing  {log_path}")
        problems += 1
    else:
        status = "ok" if age < 15 else "stale"
        print(f"log          {status}  last write {age:.0f} min ago")
        problems += 0 if age < 60 else 1

    print(f"models       {newest_model(user_dir, args.identifier)}")

    summary = db_summary(db_path)
    if not summary.get("exists"):
        print(f"database     missing  {db_path}")
        problems += 1
    elif "error" in summary:
        print(f"database     error  {summary['error'][:90]}")
        problems += 1
    else:
        print(
            f"trades       {summary['open_trades']} open, {summary['closed_trades']} closed, "
            f"realised {summary['realised']:+.2f} USDT"
        )

    errors = recent_errors(log_path)
    if errors:
        print(f"recent errors ({len(errors)}):")
        for line in errors:
            print(f"  {line[:150]}")
        problems += 1
    else:
        print("errors       none in the last 400 log lines")

    print(f"\nchecked {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
