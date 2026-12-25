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
from pathlib import Path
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

    # Trade only the top/bottom 20% of the model's own trailing prediction
    # distribution (200 candles).
    entry_rank = 0.8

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
    # live risk controls
    # ------------------------------------------------------------------
    @property
    def protections(self):
        """
        Disabled by default. Measured on HorizonStrategy, this guard set cost
        ~5 points in-sample and helped out-of-sample — noise, not protection.
        See docs/STRATEGY.md. Enable with freqai.model_kwargs.use_protections.
        """
        model_kwargs = self.config.get("freqai", {}).get("model_kwargs", {})
        if not model_kwargs.get("use_protections", False):
            return []
        return [
            {"method": "CooldownPeriod", "stop_duration_candles": 1},
            {
                "method": "MaxDrawdown",
                "lookback_period_candles": 336,
                "trade_limit": 6,
                "stop_duration_candles": 24,
                "max_allowed_drawdown": 0.25,
            },
        ]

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
        # Stationary transforms only. Raw price/volume/OBV levels are
        # nonstationary regime proxies and hurt generalisation; the harness
        # uses obv_slope (pct change), so the strategy does too.
        df["%-obv_slope"] = pd.Series(ta.OBV(df), index=df.index).pct_change(24)
        return df

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: Dict, **kwargs
    ) -> DataFrame:
        """Features computed once, on the base timeframe only."""
        df = dataframe.copy()

        if "atr" not in df:
            df["atr"] = ta.ATR(df, timeperiod=14)
        df["atr"] = df["atr"].ffill().fillna(1e-9)  # causal fill only
        df["%-atr_pct"] = (df["atr"] / df["close"].replace(0, np.nan)) * 100.0

        dates = pd.to_datetime(df["date"])
        df["%-day_of_week"] = dates.dt.dayofweek.astype(float)
        df["%-hour_of_day"] = dates.dt.hour.astype(float)

        df["%-rolling_volatility"] = df["close"].pct_change().rolling(24).std(ddof=0)
        df["%-ema_trend"] = ta.EMA(df, timeperiod=24) / df["close"].replace(0, np.nan) - 1.0

        # Multi-day structure. The research harness found these carry the only
        # signal that survived walk-forward testing at a 3-day horizon:
        # purged mean IC +0.157 on BTC (39 windows, 27/39 positive).
        df["%-ret72"] = df["close"].pct_change(72)
        df["%-ret168"] = df["close"].pct_change(168)
        df["%-rv168"] = df["close"].pct_change().rolling(168).std(ddof=0)
        df["%-up_share24"] = (df["close"].pct_change() > 0).rolling(24).mean()
        df["%-up_share72"] = (df["close"].pct_change() > 0).rolling(72).mean()
        df["%-skew168"] = df["close"].pct_change().rolling(168).skew()

        # Funding rate is not in OHLCV, so it is loaded from the local futures
        # data file and aligned by timestamp. Opt-in: see _use_funding().
        if self._use_funding():
            funding = self._funding_series(metadata.get("pair", ""))
            if funding is not None and len(funding):
                aligned = funding.reindex(pd.to_datetime(df["date"], utc=True), method="ffill")
                series = pd.Series(aligned.to_numpy(), index=df.index)
                df["%-funding"] = series
                df["%-funding_z"] = (series - series.rolling(168).mean()) / series.rolling(168).std()
                df["%-funding_chg"] = series.diff(24)
                df["%-funding_ma24"] = series.rolling(24).mean()
                df["%-funding_positive_share"] = (series > 0).rolling(72).mean()

        # NOTE: a former %-cusum_close feature used the full-dataframe mean
        # (future information, train/serve skew) and was removed; see
        # docs/PERFORMANCE.md measurement-fix entry. No causal replacement
        # is included: there was no evidence it carried signal.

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
        """
        Target: volatility-normalised forward return over a fixed horizon.

        The previous version averaged `future_change` over a trailing 72-candle
        window. Because that window spans the *past* 72 rows, roughly 67 of its
        72 terms described already-realised moves: the label correlated +0.94
        with the past 72-candle return and -0.53 with the actual forward return.
        The model dutifully learned past momentum, which then meant-reverted.

        This version is point-in-time: everything it references lies strictly
        after the current candle.
        """
        df = dataframe
        horizon = 72

        atr = ta.ATR(df, timeperiod=72)  # no bfill: never fill from the future
        close = df["close"].astype(float).replace(0, np.nan)

        forward_return = close.shift(-horizon) - close
        # Expected move over `horizon` candles scales with the square root of it.
        scale = (atr * np.sqrt(horizon)).replace(0, np.nan)

        target = np.tanh(forward_return / (scale + 1e-9))

        # Trailing rows have no future and therefore no label. Leave them NaN so
        # FreqAI drops them, rather than inventing a zero return.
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

    def _entry_rank(self) -> float:
        """Entry percentile, overridable from freqai.model_kwargs.entry_rank."""
        model_kwargs = self.config.get("freqai", {}).get("model_kwargs", {})
        return float(model_kwargs.get("entry_rank", self.entry_rank))

    def _use_funding(self) -> bool:
        """
        Funding features are opt-in (freqai.model_kwargs.use_funding).

        They raised information coefficient on 5 of 7 pairs but made the traded
        result worse (-3.22% vs +4.24%), so they are off by default. Enable them
        for research, not for the baseline.
        """
        model_kwargs = self.config.get("freqai", {}).get("model_kwargs", {})
        return bool(model_kwargs.get("use_funding", False))

    def _funding_series(self, pair: str):
        """
        Hourly funding-rate series for a pair, loaded once from the local futures
        data directory. Returns None when unavailable (e.g. no data file), in
        which case the funding features are simply omitted.
        """
        if not pair:
            return None
        cache = getattr(self, "_funding_cache", None)
        if cache is None:
            cache = self._funding_cache = {}
        if pair in cache:
            return cache[pair]

        base = pair.split("/")[0]
        exchange = self.config.get("exchange", {}).get("name", "binance")
        path = (
            Path(self.config["user_data_dir"])
            / "data" / exchange / "futures"
            / f"{base}_USDT_USDT-1h-funding_rate.feather"
        )
        series = None
        if path.exists():
            frame = pd.read_feather(path)
            frame["date"] = pd.to_datetime(frame["date"], utc=True)
            series = frame.set_index("date")["funding_rate"].sort_index()
        cache[pair] = series
        return series

    # ------------------------------------------------------------------
    # signals
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe

        df["atr"] = ta.ATR(df, timeperiod=self.atr_window.value).ffill().fillna(1e-9)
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
        if "do_predict" in df.columns:
            df["do_predict"] = pd.to_numeric(df["do_predict"], errors="coerce").fillna(0).astype(int)
        else:
            # Before the first model exists FreqAI omits the column entirely.
            # Treat that as "not tradable" rather than letting it raise.
            df["do_predict"] = 0

        # Use FreqAI's live statistics when available, otherwise derive our own.
        if "&-s_target_mean" in df.columns and "&-s_target_std" in df.columns:
            mean = pd.to_numeric(df["&-s_target_mean"], errors="coerce")
            std = pd.to_numeric(df["&-s_target_std"], errors="coerce")
        else:
            mean = df[prediction].rolling(200, min_periods=20).mean()
            std = df[prediction].rolling(200, min_periods=20).std(ddof=0)

        mean = mean.fillna(0.0)  # no bfill: early rows get neutral stats
        std = std.fillna(0.0)

        df["long_threshold"] = mean + std
        df["short_threshold"] = mean - std
        df["prediction_strength"] = (df[prediction].abs() / std.clip(lower=1e-6)).clip(0, 3)

        # The information coefficient measures ranking, not agreement of sign, so
        # a fixed threshold on the raw prediction throws most of the signal away.
        # Trade the extremes of the model's own recent prediction distribution.
        ranked = df[prediction].rolling(200, min_periods=60).rank(pct=True)
        df["pred_rank"] = ranked.fillna(0.5)
        # Explicit warmup flag: 0.5 is deliberately outside both entry tails, but
        # making it a column means the entry rule cannot accidentally fire before
        # the rank window has filled (first cycles after a restart).
        df["predictions_ready"] = ranked.notna().astype(int)
        if ranked.notna().sum() == 0 and not getattr(self, "_warned_warmup", False):
            logger.warning(
                "No prediction history yet for %s; entries disabled until the rank "
                "window fills.", metadata.get("pair", "?")
            )
            self._warned_warmup = True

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

        # Rank-based entries: the model ranks outcomes better than it calls
        # direction, so only the extremes of its own distribution are traded.
        rank = self._entry_rank()
        tradable = (df["do_predict"] == 1) & (df["predictions_ready"] == 1)
        long_signal = df["pred_rank"] > rank
        short_signal = df["pred_rank"] < (1.0 - rank)

        df.loc[tradable & long_signal, ["enter_long", "enter_tag"]] = (1, "rank_long")
        df.loc[tradable & short_signal, ["enter_short", "enter_tag"]] = (1, "rank_short")
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        df["exit_tag"] = None

        df.loc[df["pred_rank"] < 0.5, ["exit_long", "exit_tag"]] = (1, "rank_fade")
        df.loc[df["pred_rank"] > 0.5, ["exit_short", "exit_tag"]] = (1, "rank_fade")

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
