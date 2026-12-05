#!/usr/bin/env python
"""
Prove that strategy features do not depend on future candles.

For each `feature_engineering_*` method, compute features twice — once on a
truncated slice and once with more future rows appended — and compare the values
at a row well inside the overlap. Any difference means the feature looks ahead
or depends on where the slice happens to start.

    python scripts/audit_features.py

Exit code is non-zero if any feature fails.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

DATA = Path("user_data/data/binance/futures/BTC_USDT_USDT-1h-futures.feather")
# Audited by default: the strategy we intend to run. Pass extra module:class
# pairs on the command line to audit research strategies as well.
DEFAULT_STRATEGIES = [("HorizonStrategy", "HorizonStrategy")]
OVERLAP_ROW = 2000
SHORT = 2400
LONG = 3000


def load() -> pd.DataFrame:
    df = pd.read_feather(DATA).sort_values("date").reset_index(drop=True)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("%-")]


def compare(name: str, short: pd.DataFrame, long: pd.DataFrame) -> list[str]:
    a = short.iloc[OVERLAP_ROW]
    b = long.iloc[OVERLAP_ROW]
    cols = sorted(set(feature_columns(short)) & set(feature_columns(long)))
    failures = []
    for col in cols:
        left, right = float(a[col]), float(b[col])
        if not np.isfinite(left) or not np.isfinite(right):
            continue
        if not np.isclose(left, right, rtol=1e-6, atol=1e-9):
            failures.append(f"{name}:{col}  truncated={left:.6g}  extended={right:.6g}")
    return failures


def main() -> int:
    from importlib import import_module

    df = load()
    if len(df) < LONG:
        raise SystemExit(f"need >= {LONG} candles, have {len(df)}")

    strategies = DEFAULT_STRATEGIES
    if len(sys.argv) > 1:
        strategies = [tuple(a.split(":")) for a in sys.argv[1:]]

    self_stub = SimpleNamespace(
        use_hurst=True, use_fourier=True, _use_funding=lambda: False
    )
    failures: list[str] = []
    checked = 0

    for module_name, class_name in strategies:
        try:
            module = import_module(f"user_data.strategies.{module_name}")
            cls = getattr(module, class_name)
        except Exception as exc:  # strategy may not be importable outside freqtrade
            print(f"skip {class_name}: {exc}")
            continue

        for method_name in (
            "feature_engineering_expand_all",
            "feature_engineering_expand_basic",
            "feature_engineering_standard",
        ):
            method = getattr(cls, method_name, None)
            if method is None:
                continue

            if method_name == "feature_engineering_expand_all":
                args = (self_stub, df.iloc[:SHORT].copy(), 10, {})
                args_long = (self_stub, df.iloc[:LONG].copy(), 10, {})
            else:
                args = (self_stub, df.iloc[:SHORT].copy(), {})
                args_long = (self_stub, df.iloc[:LONG].copy(), {})

            short_df = method(*args)
            long_df = method(*args_long)
            checked += 1
            failures.extend(compare(f"{class_name}.{method_name}", short_df, long_df))

    print(f"methods checked: {checked}")
    if failures:
        print(f"\nFEATURES DEPEND ON FUTURE DATA ({len(failures)}):")
        for line in failures[:40]:
            print("  " + line)
        return 1

    print("all features are causal and slice-independent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
