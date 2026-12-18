#!/usr/bin/env python
"""
Diagnose model skill independently of any trading rule.

    python scripts/skill.py [identifier]

Reconstructs the strategy's target from candles, joins it to the saved
backtesting predictions, and reports:

- Spearman information coefficient (IC) between prediction and realised target
- IC against a plain 72-candle forward return
- directional hit rate
- quantile calibration: P(y < q10) and P(y > q90) should both be ~10%

IC near zero means no strategy tuning will help; the signal itself is noise.
Uncalibrated quantiles mean the interval is decorative.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import talib.abstract as ta
from scipy import stats
from scipy.stats import spearmanr

PRED_DIR = Path("user_data/models")
DATA_DIR = Path("user_data/data/binance/futures")
PAIR_BY_TOKEN = {
    "btc": "BTC/USDT:USDT",
    "eth": "ETH/USDT:USDT",
    "sol": "SOL/USDT:USDT",
    "bnb": "BNB/USDT:USDT",
    "xrp": "XRP/USDT:USDT",
    "ada": "ADA/USDT:USDT",
    "doge": "DOGE/USDT:USDT",
}

# Must match FreqAIStrategy.set_freqai_targets.
HORIZON = 72


def load_candles(pair: str) -> pd.DataFrame:
    base = pair.split("/")[0]
    path = DATA_DIR / f"{base}_USDT_USDT-1h-futures.feather"
    df = pd.read_feather(path)
    df["date"] = pd.to_datetime(df["date"], utc=True)
    return df.reset_index(drop=True)


def build_target(df: pd.DataFrame) -> pd.Series:
    """Mirror FreqAIStrategy.set_freqai_targets exactly."""
    horizon = HORIZON
    atr = ta.ATR(df, timeperiod=72)  # no bfill: never fill from the future
    close = df["close"].astype(float).replace(0, np.nan)
    forward_return = close.shift(-horizon) - close
    scale = (atr * np.sqrt(horizon)).replace(0, np.nan)
    return np.tanh(forward_return / (scale + 1e-9))


def main() -> int:
    identifier = sys.argv[1] if len(sys.argv) > 1 else "tcn-demo"
    pred_files = sorted((PRED_DIR / identifier / "backtesting_predictions").glob("*.feather"))
    if not pred_files:
        raise SystemExit(f"no predictions for identifier {identifier!r}")

    frames = []
    for path in pred_files:
        token = path.name.split("_")[1]
        pair = PAIR_BY_TOKEN.get(token)
        if pair is None:
            continue
        candles = load_candles(pair)
        candles["target"] = build_target(candles)
        candles["fwd_h"] = candles["close"].shift(-HORIZON) / candles["close"] - 1.0

        preds = pd.read_feather(path)
        preds["date"] = pd.to_datetime(preds["date"], utc=True)
        merged = preds.merge(candles[["date", "target", "fwd_h"]], on="date", how="left")
        merged["pair"] = pair
        merged["window"] = path.name
        frames.append(merged)

    df = pd.concat(frames, ignore_index=True).dropna(subset=["target"])
    print(f"identifier: {identifier}")
    print(f"rows:       {len(df)}  ({df['window'].nunique()} windows, "
          f"{df['pair'].nunique()} pairs)\n")

    centred = df["&-s_target"] - df["&-s_target"].mean()
    if centred.abs().sum() == 0:
        print("predictions are constant; nothing to measure")
        return 0

    ic_target = spearmanr(df["&-s_target"], df["target"]).statistic
    ic_fwd = spearmanr(df["&-s_target"], df["fwd_h"]).statistic
    hit = (np.sign(df["&-s_target"]) == np.sign(df["target"])).mean()

    print(f"IC vs target        {ic_target:+.4f}")
    print(f"IC vs {HORIZON}-candle fwd {ic_fwd:+.4f}")
    print(f"directional hit     {hit:.1%}")

    if {"&-s_down", "&-s_up"} <= set(df.columns):
        below = (df["target"] < df["&-s_down"]).mean()
        above = (df["target"] > df["&-s_up"]).mean()
        print("\nquantile calibration (ideal 10% / 10%)")
        print(f"P(target < q10)     {below:.1%}")
        print(f"P(target > q90)     {above:.1%}")

    print("\nper-window skill")
    per_window = df.groupby("window").apply(
        lambda g: pd.Series(
            {
                "ic": spearmanr(g["&-s_target"], g["target"]).statistic,
                "hit": (np.sign(g["&-s_target"]) == np.sign(g["target"])).mean(),
            }
        ),
        include_groups=False,
    )
    print(per_window.round(3).to_string())

    # Pooled IC mixes windows with different prediction levels and can invert
    # sign through Simpson's paradox. The per-window mean is the honest measure.
    ics = per_window["ic"]
    n = len(ics)
    mean_ic, sd_ic = ics.mean(), ics.std(ddof=1)
    t_stat = mean_ic / (sd_ic / np.sqrt(n)) if sd_ic > 0 else 0.0
    p_value = 2 * (1 - stats.t.cdf(abs(t_stat), n - 1))

    print(f"\nwindows              {n}")
    print(f"mean IC              {mean_ic:+.4f}  (sd {sd_ic:.3f})")
    print(f"windows with IC > 0  {(ics > 0).sum()} / {n}")
    print(f"t / p                {t_stat:+.2f} / {p_value:.3f}")
    print(f"mean hit rate        {per_window['hit'].mean():.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
