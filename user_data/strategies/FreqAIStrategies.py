"""
Shared example strategy driving either the LSTMRegressor or the TCNRegressor.

The prediction (`&-s_target`) is a volatility-normalised forward-return score in
[-1, 1]. Entries fire when the prediction clears a dynamic threshold derived from
its own rolling distribution and agrees with the short-term trend.

Everything here is deliberately self-contained: no network calls, no files
written during a backtest, no monkey-patching of freqtrade.
"""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd
import talib.abstract as ta
from pandas import DataFrame
from scipy.fftpack import fft
from technical import qtpylib
from technical.qtpylib import crossed_above, crossed_below

from freqtrade.strategy import IStrategy, IntParameter

logger = logging.getLogger(__name__)


def _zscore(series: pd.Series) -> pd.Series:
    """NaN-safe z-score (scipy.stats.zscore drops NaNs and breaks lengths)."""
    std = series.std(ddof=0)
    if not np.isfinite(std) or std == 0:
        return pd.Series(0.0, index=series.index)
    return ((series - series.mean()) / std).fillna(0.0)


def _rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=max(2, window // 4)).mean()
    std = series.rolling(window, min_periods=max(2, window // 4)).std(ddof=0)
    return ((series - mean) / std.replace(0, np.nan)).clip(-3, 3).fillna(0.0)


class FreqAIStrategy(IStrategy):
    """LSTM-driven long/short strategy for the 1h timeframe."""

    INTERFACE_VERSION = 3

    timeframe = "1h"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # FreqAI needs history before the first training window; 300 candles covers
    # the longest rolling window used below (fourier/hurst at 72 + warmup).
    startup_candle_count = 400

    minimal_roi = {"0": 0.30}
    stoploss = -0.12
    trailing_stop = False

    # --- tunables ----------------------------------------------------------
    atr_window = IntParameter(12, 72, default=24, space="buy", optimize=False)
    vol_window = IntParameter(12, 96, default=24, space="buy", optimize=False)
    trend_window = IntParameter(12, 96, default=48, space="buy", optimize=False)

    # feature-engineering switches (set from config if desired)
    use_hurst = True
    use_fourier = True

    plot_config = {
        "main_plot": {"ema_trend": {"color": "orange"}},
        "subplots": {
            "prediction": {
                "&-s_target": {"color": "blue"},
                "long_threshold": {"color": "green"},
                "short_threshold": {"color": "red"},
            },
            "strength": {"prediction_strength": {"color": "purple"}},
        },
    }

    # ------------------------------------------------------------------
    # FreqAI feature engineering
    # ------------------------------------------------------------------
    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: Dict, **kwargs
    ) -> DataFrame:
        """Features re-computed for every period in `indicator_periods_candles`."""
        df = dataframe.copy()

        df[f"%-rsi-{period}"] = ta.RSI(df, timeperiod=period)

        bollinger = qtpylib.bollinger_bands(
            qtpylib.typical_price(df), window=period, stds=2.0
        )
        width = (bollinger["upper"] - bollinger["lower"]) / bollinger["mid"].replace(0, np.nan)
        df[f"%-bb_width_pct-{period}"] = width.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        df[f"%-roc-{period}"] = ta.ROC(df, timeperiod=period)
        df[f"%-volume_roc-{period}"] = ta.ROC(df["volume"], timeperiod=period)
        df[f"%-volume_rsi-{period}"] = ta.RSI(df["volume"], timeperiod=period)

        return df

    def feature_engineering_expand_basic(
        self, dataframe: DataFrame, metadata: Dict, **kwargs
    ) -> DataFrame:
        """Features computed once per timeframe."""
        df = dataframe.copy()
        df["%-pct_change"] = df["close"].pct_change()
        df["%-raw_volume"] = df["volume"]
        df["%-raw_price"] = df["close"]
        df["%-obv"] = ta.OBV(df)
        return df

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: Dict, **kwargs
    ) -> DataFrame:
        """Features computed once, on the base timeframe only."""
        df = dataframe.copy()

        if "atr" not in df:
            df["atr"] = ta.ATR(df, timeperiod=14)
        df["atr"] = df["atr"].bfill().fillna(1e-9)
        df["%-atr_pct"] = (df["atr"] / df["close"].replace(0, np.nan)) * 100.0

        dates = pd.to_datetime(df["date"])
        df["%-day_of_week"] = dates.dt.dayofweek.astype(float)
        df["%-hour_of_day"] = dates.dt.hour.astype(float)

        df["%-rolling_volatility"] = df["close"].pct_change().rolling(24).std(ddof=0)
        df["%-ema_trend"] = ta.EMA(df, timeperiod=24) / df["close"].replace(0, np.nan) - 1.0

        # structural break detector (not expanded across periods)
        df["%-cusum_close"] = (df["close"] - df["close"].mean()).cumsum()

        if self.use_hurst:
            max_lag = 20

            def hurst(ts: np.ndarray) -> float:
                if len(ts) < max_lag:
                    return np.nan
                lags = range(2, max_lag)
                tau = [np.std(ts[lag:] - ts[:-lag]) for lag in lags]
                if np.any(np.asarray(tau) <= 0):
                    return np.nan
                return np.polyfit(np.log(list(lags)), np.log(tau), 1)[0]

            df["%-hurst"] = df["close"].rolling(72).apply(hurst, raw=True)
            df["%-hurst"] = df["%-hurst"].fillna(0.5)

        if self.use_fourier:
            def spectral_energy(ts: np.ndarray, n_components: int = 3) -> float:
                if len(ts) < 8:
                    return np.nan
                return float(np.abs(fft(ts - ts.mean())[1 : n_components + 1]).sum())

            energy = df["close"].rolling(72).apply(spectral_energy, raw=True)
            df["%-fourier_energy"] = (energy / (df["atr"] + 1e-6)).fillna(0.0)

        feature_cols = [c for c in df.columns if c.startswith("%-")]
        df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return df

    # ------------------------------------------------------------------
    # target
    # ------------------------------------------------------------------
    def set_freqai_targets(self, dataframe: DataFrame, metadata: Dict, **kwargs) -> DataFrame:
        df = dataframe
        window = 72
        min_look, max_look = 5, 24

        atr = ta.ATR(df, timeperiod=window).bfill().fillna(1e-9)
        close = df["close"].astype(float).replace(0, np.nan).bfill()

        # Volatility-scaled horizon: calm markets look further ahead.
        lookahead = (
            ((atr / close) * 100.0)
            .clip(min_look, max_look)
            .fillna(10)
            .round()
            .astype(int)
        )

        # Vectorised variable-horizon forward return (one shift per horizon value).
        future_change = pd.Series(np.nan, index=df.index, dtype=float)
        for k in range(min_look, max_look + 1):
            mask = lookahead == k
            if mask.any():
                future_change[mask] = close.shift(-k)[mask] - close[mask]

        trend_strength = future_change.rolling(window, min_periods=window // 4).mean()
        target = np.tanh(trend_strength / (atr + 1e-6)).fillna(0.0)

        # Quantile models need one target column per predicted quantile. FreqAI
        # derives `label_list` from every column containing "&", in dataframe
        # order, so the three columns must stay in ascending quantile order:
        # down (0.1), target (0.5), up (0.9). All three hold the same realised
        # series; they are three views of one target, not three quantities.
        if self._use_quantile_targets():
            df["&-s_down"] = target
            df["&-s_target"] = target
            df["&-s_up"] = target
        else:
            df["&-s_target"] = target
        return df

    def _use_quantile_targets(self) -> bool:
        """True when the configured freqaimodel emits quantiles instead of a point."""
        model_kwargs = self.config.get("freqai", {}).get("model_kwargs", {})
        return bool(model_kwargs.get("quantile_head", False))

    # ------------------------------------------------------------------
    # signals
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe

        df["atr"] = ta.ATR(df, timeperiod=self.atr_window.value).ffill().bfill().fillna(1e-9)
        df["vol_rank"] = df["volume"].rolling(self.vol_window.value).rank(pct=True).fillna(0.0)

        trend = df["close"].pct_change(self.trend_window.value)
        df["trend"] = trend.rolling(max(2, self.trend_window.value // 4)).mean().fillna(0.0)
        df["trend_z"] = _rolling_zscore(df["trend"], 100)

        df = self.freqai.start(df, metadata, self)

        prediction = "&-s_target"
        if prediction not in df.columns:
            logger.warning("FreqAI produced no prediction column; emitting no signals.")
            df[prediction] = 0.0

        df[prediction] = pd.to_numeric(df[prediction], errors="coerce").fillna(0.0)
        df["do_predict"] = pd.to_numeric(df.get("do_predict", 0), errors="coerce").fillna(0).astype(int)

        # Use FreqAI's live statistics when available, otherwise derive our own.
        if "&-s_target_mean" in df.columns and "&-s_target_std" in df.columns:
            mean = pd.to_numeric(df["&-s_target_mean"], errors="coerce")
            std = pd.to_numeric(df["&-s_target_std"], errors="coerce")
        else:
            mean = df[prediction].rolling(200, min_periods=20).mean()
            std = df[prediction].rolling(200, min_periods=20).std(ddof=0)

        mean = mean.bfill().fillna(0.0)
        std = std.bfill().fillna(0.0)

        df["long_threshold"] = mean + std
        df["short_threshold"] = mean - std
        df["prediction_strength"] = (df[prediction].abs() / std.clip(lower=1e-6)).clip(0, 3)

        # Quantile models expose an interval. Use its width as a confidence
        # filter: skip entries while the model is unusually uncertain.
        if self._use_quantile_targets() and {"&-s_down", "&-s_up"} <= set(df.columns):
            down = pd.to_numeric(df["&-s_down"], errors="coerce").fillna(0.0)
            up = pd.to_numeric(df["&-s_up"], errors="coerce").fillna(0.0)
            df["&-s_down"] = down
            df["&-s_up"] = up
            df["prediction_width"] = (up - down).clip(lower=0.0)
            df["width_threshold"] = (
                df["prediction_width"]
                .rolling(200, min_periods=20)
                .median()
                .bfill()
                .fillna(0.0)
            )
        else:
            df["prediction_width"] = 0.0
            df["width_threshold"] = 0.0

        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["enter_long"] = 0
        df["enter_short"] = 0
        df["enter_tag"] = None

        tradable = (df["do_predict"] == 1) & (df["vol_rank"] > 0.5)

        # When the model reports an interval, reject only unusually wide ones.
        # A quantile series is smooth, so an absolute crossing trigger fires far
        # too rarely to trade. Levels are the natural condition here.
        use_quantiles = self._use_quantile_targets() and {"&-s_down", "&-s_up"} <= set(df.columns)
        if use_quantiles:
            tradable &= df["prediction_width"] <= 1.5 * df["width_threshold"]

        if use_quantiles:
            # Long only when even the pessimistic quantile is positive.
            long_signal = (df["&-s_down"] > 0) & (df["trend_z"] > 0)
            short_signal = (df["&-s_up"] < 0) & (df["trend_z"] < 0)
        else:
            long_signal = crossed_above(df["&-s_target"], df["long_threshold"]) & (df["trend_z"] > 0)
            short_signal = crossed_below(df["&-s_target"], df["short_threshold"]) & (df["trend_z"] < 0)

        df.loc[tradable & long_signal, ["enter_long", "enter_tag"]] = (1, "lstm_long")
        df.loc[tradable & short_signal, ["enter_short", "enter_tag"]] = (1, "lstm_short")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        df["exit_tag"] = None

        use_quantiles = self._use_quantile_targets() and {"&-s_down", "&-s_up"} <= set(df.columns)

        if use_quantiles:
            # Leave the long when the pessimistic bound turns negative, and the
            # short when the optimistic bound turns positive.
            df.loc[df["&-s_down"] < 0, ["exit_long", "exit_tag"]] = (1, "quantile_flip")
            df.loc[df["&-s_up"] > 0, ["exit_short", "exit_tag"]] = (1, "quantile_flip")
        else:
            df.loc[
                crossed_below(df["&-s_target"], df["long_threshold"]),
                ["exit_long", "exit_tag"],
            ] = (1, "lstm_reverse")
            df.loc[
                crossed_above(df["&-s_target"], df["short_threshold"]),
                ["exit_short", "exit_tag"],
            ] = (1, "lstm_reverse")

        return df


class BaselineLSTMStrategy(FreqAIStrategy):
    """
    Minimal point-estimate baseline.

    Inherits all feature engineering and target construction from FreqAIStrategy,
    but trades on the raw prediction with no volume, trend, confidence or
    interval filters. Its purpose is measurement: it isolates how much signal the
    model itself carries, so filter performance can be judged against it.
    """

    minimal_roi = {"0": 0.25}
    stoploss = -0.10

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["enter_long"] = 0
        df["enter_short"] = 0
        df["enter_tag"] = None

        usable = df["do_predict"] == 1
        df.loc[usable & (df["&-s_target"] > 0), ["enter_long", "enter_tag"]] = (1, "baseline_long")
        df.loc[usable & (df["&-s_target"] < 0), ["enter_short", "enter_tag"]] = (1, "baseline_short")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        df["exit_tag"] = None

        df.loc[df["&-s_target"] < 0, ["exit_long", "exit_tag"]] = (1, "baseline_flip")
        df.loc[df["&-s_target"] > 0, ["exit_short", "exit_tag"]] = (1, "baseline_flip")
        return df


class BaselineTCNStrategy(FreqAIStrategy):
    """
    Minimal quantile baseline.

    Longs only while the 0.1 quantile is positive, shorts only while the 0.9
    quantile is negative, exits on the flip. No volume, trend or width filters.

    Comparing this against FreqAIStrategy separates two things that are easy to
    confuse: whether the model predicts well, and whether the filters help.
    """

    minimal_roi = {"0": 0.25}
    stoploss = -0.10

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["enter_long"] = 0
        df["enter_short"] = 0
        df["enter_tag"] = None

        usable = df["do_predict"] == 1
        df.loc[usable & (df["&-s_down"] > 0), ["enter_long", "enter_tag"]] = (1, "baseline_long")
        df.loc[usable & (df["&-s_up"] < 0), ["enter_short", "enter_tag"]] = (1, "baseline_short")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        df["exit_tag"] = None

        df.loc[df["&-s_down"] < 0, ["exit_long", "exit_tag"]] = (1, "baseline_flip")
        df.loc[df["&-s_up"] > 0, ["exit_short", "exit_tag"]] = (1, "baseline_flip")
        return df
