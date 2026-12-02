"""
Fast signal research harness. Run from the repository root.

Trains a gradient-boosted model with a FreqAI-like walk-forward and reports
information coefficient per window. No FreqAI, no torch, seconds per experiment.

    python scripts/research.py
"""

from __future__ import annotations

import itertools
import glob

import numpy as np
import pandas as pd
import talib.abstract as ta
from scipy import stats
from technical import qtpylib

DATA = "user_data/data/binance/futures"
PAIRS = {"BTC": f"{DATA}/BTC_USDT_USDT-1h-futures.feather",
         "ETH": f"{DATA}/ETH_USDT_USDT-1h-futures.feather"}
FUNDING = {"BTC": f"{DATA}/BTC_USDT_USDT-1h-funding_rate.feather",
           "ETH": f"{DATA}/ETH_USDT_USDT-1h-funding_rate.feather"}

TRAIN, TEST = 1440, 240  # 60d / 10d, same as the FreqAI config


def load(pair: str) -> pd.DataFrame:
    df = pd.read_feather(PAIRS[pair])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df = df.sort_values("date").reset_index(drop=True)

    fund = pd.read_feather(FUNDING[pair])
    fund["date"] = pd.to_datetime(fund["date"], utc=True)
    fund = fund.set_index("date")["funding_rate"].sort_index()
    # 8-hourly funding forward-filled onto the hourly grid, causal by nature
    df["funding"] = fund.reindex(df["date"], method="ffill").to_numpy()
    return df


def base_features(df: pd.DataFrame) -> pd.DataFrame:
    """The strategy's current indicator family."""
    out = pd.DataFrame(index=df.index)
    close, vol = df["close"], df["volume"]

    out["ret1"] = close.pct_change()
    out["ret24"] = close.pct_change(24)
    out["rsi14"] = ta.RSI(df, timeperiod=14)
    out["roc5"] = ta.ROC(df, timeperiod=5)
    out["roc24"] = ta.ROC(df, timeperiod=24)

    bb = qtpylib.bollinger_bands(qtpylib.typical_price(df), window=20, stds=2)
    out["bb_width"] = (bb["upper"] - bb["lower"]) / bb["mid"]
    out["atr_pct"] = ta.ATR(df, timeperiod=24) / close
    out["vol_roc"] = ta.ROC(vol, timeperiod=24)
    out["obv_slope"] = pd.Series(ta.OBV(df), index=df.index).pct_change(24)
    out["ema_gap"] = ta.EMA(df, timeperiod=24) / close - 1.0
    out["rv24"] = out["ret1"].rolling(24).std()
    out["hour"] = df["date"].dt.hour.astype(float)
    out["dow"] = df["date"].dt.dayofweek.astype(float)
    return out


def extended_features(df: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Adds funding, cross-asset and multi-day horizon features."""
    out = base_features(df)

    out["ret72"] = df["close"].pct_change(72)
    out["ret168"] = df["close"].pct_change(168)
    out["rv168"] = out["ret1"].rolling(168).std()
    # trend persistence: share of last 24 candles that closed up
    out["up_share24"] = (out["ret1"] > 0).rolling(24).mean()

    funding = df["funding"]
    out["funding"] = funding
    out["funding_z"] = (funding - funding.rolling(168).mean()) / funding.rolling(168).std()
    out["funding_chg"] = funding.diff(24)
    out["funding_ma"] = funding.rolling(24).mean()

    merged = df[["date"]].assign(_i=df.index).merge(
        other[["date", "close", "funding"]].rename(
            columns={"close": "o_close", "funding": "o_funding"}
        ),
        on="date",
        how="left",
    )
    merged = merged.sort_values("_i").reset_index(drop=True)

    o_ret24 = merged["o_close"].pct_change(24)
    my_ret24 = df["close"].pct_change(24).reset_index(drop=True)
    out["rel_ret24"] = (my_ret24 - o_ret24).to_numpy()
    out["corr72"] = (
        out["ret1"].rolling(72).corr(pd.Series(out["ret1"]).reset_index(drop=True))
    )  # placeholder, replaced below
    out["funding_spread"] = (funding - merged["o_funding"]).to_numpy()
    out["ret1"] = out["ret1"]  # keep

    # rolling correlation with the other asset
    a = out["ret1"].reset_index(drop=True)
    b = merged["o_close"].pct_change().reset_index(drop=True)
    out["corr72"] = a.rolling(72).corr(b).to_numpy()
    return out


def own_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Base indicators plus multi-day structure, from OHLCV only.

    This is the set that produced the repo's headline finding: BTC at a 72-candle
    horizon, mean IC +0.274, t=3.43, 14/16 windows positive.
    """
    out = base_features(df)
    close = df["close"]
    out["ret72"] = close.pct_change(72)
    out["ret168"] = close.pct_change(168)
    out["rv168"] = out["ret1"].rolling(168).std()
    out["up_share24"] = (out["ret1"] > 0).rolling(24).mean()
    out["up_share72"] = (out["ret1"] > 0).rolling(72).mean()
    out["skew168"] = out["ret1"].rolling(168).skew()
    return out


def targets(df: pd.DataFrame, horizon: int) -> pd.DataFrame:
    close = df["close"]
    atr = ta.ATR(df, timeperiod=72).bfill().fillna(1e-9)
    scale = (atr * np.sqrt(horizon)).replace(0, np.nan)

    fwd = close.shift(-horizon) / close - 1.0
    out = pd.DataFrame(index=df.index)
    out["abs"] = np.tanh((close.shift(-horizon) - close) / (scale + 1e-9))
    out["fwd_raw"] = fwd
    return out


def walk_forward(pair: str, frames: dict, te: pd.DataFrame, fwd: pd.Series,
                 feature_cols: list[str], label: str, results: list) -> None:
    from xgboost import XGBRegressor

    X = te[feature_cols]
    y = fwd

    ics, hits = [], []
    n = len(te)
    for start in range(0, n - TRAIN - TEST, TEST):
        tr = slice(start, start + TRAIN)
        va = slice(start + TRAIN, start + TRAIN + TEST)

        Xtr, ytr = X.iloc[tr], y.iloc[tr]
        Xva, yva = X.iloc[va], y.iloc[va]
        mask = ytr.notna() & Xtr.notna().all(axis=1)
        if mask.sum() < 200:
            continue
        m = XGBRegressor(
            n_estimators=300, max_depth=4, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=4,
            random_state=42, verbosity=0,
        )
        m.fit(Xtr[mask], ytr[mask])

        vmask = yva.notna() & Xva.notna().all(axis=1)
        if vmask.sum() < 50:
            continue
        pred = m.predict(Xva[vmask])
        ics.append(stats.spearmanr(pred, yva[vmask]).statistic)
        hits.append((np.sign(pred) == np.sign(yva[vmask])).mean())

    if len(ics) < 5:
        return
    ics = np.array(ics)
    n_w = len(ics)
    t = ics.mean() / (ics.std(ddof=1) / np.sqrt(n_w))
    results.append({
        "label": label,
        "pair": pair,
        "windows": n_w,
        "mean_ic": ics.mean(),
        "sd": ics.std(ddof=1),
        "t": t,
        "p": 2 * (1 - stats.t.cdf(abs(t), n_w - 1)),
        "pos_share": (ics > 0).mean(),
        "hit": np.mean(hits),
    })


def main() -> None:
    frames = {p: load(p) for p in PAIRS}
    results: list[dict] = []

    for pair in PAIRS:
        other = frames["ETH" if pair == "BTC" else "BTC"]
        feature_sets = (
            ("base", base_features(frames[pair])),
            ("ext", extended_features(frames[pair], other)),
            ("own", own_features(frames[pair])),
        )

        # absolute target
        for h in (24, 72, 168):
            t = targets(frames[pair], h)
            for name, feats in feature_sets:
                cols = [c for c in feats.columns if feats[c].notna().sum() > 500]
                walk_forward(pair, frames, feats, t["abs"], cols,
                             f"abs_h{h}_{name}", results)

        # relative target: own forward return minus the cross-sectional mean
        for h in (24, 72, 168):
            mine = targets(frames[pair], h)["fwd_raw"]
            theirs = targets(other, h)["fwd_raw"]
            rel = pd.Series(mine.to_numpy() - theirs.to_numpy(), index=frames[pair].index)
            for name, feats in feature_sets:
                cols = [c for c in feats.columns if feats[c].notna().sum() > 500]
                walk_forward(pair, frames, feats, rel, cols,
                             f"rel_h{h}_{name}", results)

    df = pd.DataFrame(results).sort_values("mean_ic", ascending=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
