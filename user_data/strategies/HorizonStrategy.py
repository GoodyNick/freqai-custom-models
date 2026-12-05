"""
HorizonStrategy — a complete trading strategy built on the research in
docs/PERFORMANCE.md.

Provenance of each design decision
----------------------------------
* Target: point-in-time 72-candle (3 day) forward return, volatility-normalised.
  The earlier version averaged forward changes over a trailing window, which made
  the label 93% past information (corr +0.94 with past return, -0.53 with future).
* Features: the standard indicator set plus multi-day structure
  (ret72, ret168, rv168, up_share24/72, skew168). These are what lifted
  out-of-sample information coefficient on every pair tested.
* Entries: the top/bottom 5% of the model's own trailing 200-candle prediction
  distribution. The information coefficient measures ranking, and directional
  hit rate is near 0.50, so trading the sign of a prediction discards most of the
  signal. Concentrating on the tails also cut fee drag from 83% of gross to 17%.
* No funding features: they raised IC but made the traded result worse.
* One position per pair, 1x leverage: the edge is too small to survive
  liquidation risk, and leverage only scales noise.

What is new here versus the research strategies
-----------------------------------------------
The trading logic is complete rather than a baseline:

1. Rank-fade exit is the primary exit. The model's 3-day horizon describes what
   it predicts, not how long to hold; a 72-candle cap was tested and rejected
   because it forced round trips on still-favourable positions.
2. A two-week safety cap bounds any position riding a dead signal (for example
   after model expiry, when predictions go null and rank fade cannot fire).
3. Cooldown and max-drawdown protections, which a per-trade stoploss cannot catch.
4. Explicit 1x leverage.
5. Stale-data guard: no entry if the feed has stopped updating.
6. Model-expiry and warmup are treated as "not tradable" rather than silently
   emitting neutral signals.

Feature engineering intentionally reproduces FreqAIStrategy exactly, so models
trained by that strategy can be reused to evaluate this one.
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

from freqtrade.exchange import timeframe_to_minutes
from freqtrade.strategy import IStrategy, IntParameter

logger = logging.getLogger(__name__)

TAG_LONG = "rank_long"
TAG_SHORT = "rank_short"


class HorizonStrategy(IStrategy):
    """3-day horizon, rank-extreme entries, horizon-bounded holding."""

    INTERFACE_VERSION = 3

    timeframe = "1h"
    can_short = True
    process_only_new_candles = True
    use_exit_signal = True
    exit_profit_only = False
    ignore_roi_if_entry_signal = False

    # Covers the longest rolling window used by the features (168) plus warmup.
    startup_candle_count = 400

    # Deliberately out of reach: exits are signal-driven, horizon-bounded and
    # stoploss-guarded. ROI is left as a safety net against a runaway winner only.
    minimal_roi = {"0": 0.30}

    # Catastrophe brake. With 1h crypto volatility a fixed 12% stop is roughly 2
    # sigma over a 3-day hold, so it gets hit routinely: in one test 15 stops at
    # -12.08% erased 173 winning exits averaging +1.00%. Overridable from
    # freqai.model_kwargs.stoploss so stop width can be measured rather than assumed.
    stoploss = -0.12
    trailing_stop = False

    # --- tunables ----------------------------------------------------------
    atr_window = IntParameter(12, 72, default=24, space="buy", optimize=False)

    # Enter only the extreme 5% of the model's own trailing prediction ranking.
    entry_rank = 0.95
    rank_window = 200
    rank_min_periods = 60

    # The model predicts 72 candles ahead, but that is a *prediction* horizon, not
    # a holding horizon. Cutting at 72 forced round trips on positions whose rank
    # was still favourable: on a like-for-like window it raised trades 26 -> 31
    # and turned +2.61 into -1.94. Kept as a much longer safety cap, so a position
    # can never ride indefinitely on a dead signal (e.g. after model expiry), but
    # normal trades are governed by rank fade and the stoploss.
    max_holding_candles = 336

    use_hurst = True
    use_fourier = True

    plot_config = {
        "main_plot": {"ema_trend": {"color": "orange"}},
        "subplots": {
            "prediction": {
                "&-s_target": {"color": "blue"},
                "pred_rank": {"color": "purple"},
            },
            "exposure": {"predictions_ready": {"color": "green"}},
        },
    }

    # ------------------------------------------------------------------
    # risk controls that are strategy-side, not operational
    # ------------------------------------------------------------------
    def __init__(self, config: dict, *args, **kwargs):
        super().__init__(config, *args, **kwargs)
        override = config.get("freqai", {}).get("model_kwargs", {}).get("stoploss")
        if override is not None:
            self.stoploss = float(override)

    @property
    def protections(self):
        """
        Disabled by default, and that is a measured decision rather than an
        omission.

        Tested on both regimes with `--enable-protections`:

            guard            IS        OOS
            none           +0.55%    +3.63%
            10% drawdown   -4.81%    +4.07%
            25% drawdown   -0.78%    +7.06%
            3-candle cool  -4.81%    +4.07%

        The 10% breaker fired on ordinary bad streaks (eight -12% stops on 10%
        stakes is a ~10% account move) and halted trading during recoveries. The
        25% version helped out-of-sample and hurt in-sample, i.e. noise. Only the
        uncovered configuration is positive in both periods.

        Enable with freqai.model_kwargs.use_protections = true when trading real
        money; the guards below are conservative and calibrated for it.
        """
        model_kwargs = self.config.get("freqai", {}).get("model_kwargs", {})
        if not model_kwargs.get("use_protections", False):
            return []

        cooldown = int(model_kwargs.get("cooldown_candles", 1))
        guards = []
        if cooldown > 0:
            guards.append({"method": "CooldownPeriod", "stop_duration_candles": cooldown})
        guards.append(
            {
                "method": "MaxDrawdown",
                # trade_limit is calibrated to this strategy's frequency: ~0.8
                # trades/day across four pairs means ~10 in 14 days. The usual
                # default of 20 would make the protection unreachable.
                "lookback_period_candles": 336,
                "trade_limit": 6,
                "stop_duration_candles": 24,
                "max_allowed_drawdown": float(
                    model_kwargs.get("max_drawdown_guard", 0.25)
                ),
            }
        )
        return guards

    def leverage(
        self, pair, current_time, current_rate, proposed_leverage,
        max_leverage, entry_tag, side, **kwargs,
    ) -> float:
        """1x only. The measured edge cannot survive liquidation risk."""
        return 1.0

    def custom_exit(
        self, pair, trade, current_time, current_rate, current_profit, **kwargs
    ):
        """
        Safety cap, not the primary exit. A position older than two weeks is
        riding a signal that has long expired (for example after model expiry,
        when predictions go null and rank fade cannot fire). Normal exits are the
        rank fade and the stoploss. `.total_seconds()` is used deliberately:
        `.seconds` wraps at 24h.
        """
        held_minutes = (current_time - trade.open_date_utc).total_seconds() / 60.0
        held_candles = held_minutes / timeframe_to_minutes(self.timeframe)
        if held_candles >= self.max_holding_candles:
            return "max_holding"

        # Exit when FreqAI reports the model as expired (do_predict == 2). With
        # null predictions the rank-fade exit cannot fire, so without this a
        # position would ride until the safety cap or the stoploss.
        try:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe is not None and not dataframe.empty:
                if int(dataframe.iloc[-1].get("do_predict", 1)) == 2:
                    return "model_expired"
        except Exception:
            logger.exception("model-expiry check failed for %s", pair)

        return None

    def confirm_trade_entry(
        self, pair, order_type, amount, rate, time_in_force,
        current_time, entry_tag, side, **kwargs,
    ) -> bool:
        """Refuse to trade on a feed that has gone stale."""
        try:
            dataframe, _ = self.dp.get_analyzed_dataframe(pair, self.timeframe)
            if dataframe is None or dataframe.empty:
                return False
            last = pd.Timestamp(dataframe.iloc[-1]["date"])
            now = pd.Timestamp(current_time)
            if last.tzinfo is None:
                last = last.tz_localize("UTC")
            if now.tzinfo is None:
                now = now.tz_localize("UTC")
            age_minutes = (now - last).total_seconds() / 60.0
            if age_minutes > 2 * timeframe_to_minutes(self.timeframe):
                logger.warning(
                    "%s: last candle is %.0f minutes old, skipping entry", pair, age_minutes
                )
                return False
        except Exception:
            logger.exception("stale-data guard failed; allowing the entry")
        return True

    # ------------------------------------------------------------------
    # FreqAI feature engineering (identical to the research strategy)
    # ------------------------------------------------------------------
    def feature_engineering_expand_all(
        self, dataframe: DataFrame, period: int, metadata: Dict, **kwargs
    ) -> DataFrame:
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
        df = dataframe.copy()
        df["%-pct_change"] = df["close"].pct_change()
        df["%-raw_volume"] = df["volume"]
        df["%-raw_price"] = df["close"]
        df["%-obv"] = ta.OBV(df)
        return df

    def feature_engineering_standard(
        self, dataframe: DataFrame, metadata: Dict, **kwargs
    ) -> DataFrame:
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

        # Multi-day structure: the only features that survived walk-forward
        # testing at a 3-day horizon on every pair.
        df["%-ret72"] = df["close"].pct_change(72)
        df["%-ret168"] = df["close"].pct_change(168)
        df["%-rv168"] = df["close"].pct_change().rolling(168).std(ddof=0)
        df["%-up_share24"] = (df["close"].pct_change() > 0).rolling(24).mean()
        df["%-up_share72"] = (df["close"].pct_change() > 0).rolling(72).mean()
        df["%-skew168"] = df["close"].pct_change().rolling(168).skew()

        # Causal, window-invariant CUSUM: rolling sum of deviations from a rolling
        # mean. The inherited version subtracted the mean of the *entire*
        # dataframe, so every row's value depended on rows after it and on where
        # the slice started — different in training (60 days) versus live (~400
        # candles). That is both a lookahead and a train/serve skew.
        deviation = df["close"] - df["close"].rolling(72).mean()
        df["%-cusum_close"] = deviation.rolling(72).sum().fillna(0.0)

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
        Point-in-time 3-day forward return, normalised by ATR * sqrt(horizon).

        Three identical target columns are written because the TCN emits three
        quantiles and FreqAI requires one label column per output. They are the
        same series, not three different quantities.
        """
        df = dataframe
        horizon = 72

        atr = ta.ATR(df, timeperiod=72).bfill().fillna(1e-9)
        close = df["close"].astype(float).replace(0, np.nan).bfill()

        forward_return = close.shift(-horizon) - close
        scale = (atr * np.sqrt(horizon)).replace(0, np.nan)
        target = np.tanh(forward_return / (scale + 1e-9))

        df["&-s_down"] = target
        df["&-s_target"] = target
        df["&-s_up"] = target
        return df

    # ------------------------------------------------------------------
    # signals
    # ------------------------------------------------------------------
    def populate_indicators(self, dataframe: DataFrame, metadata: dict) -> DataFrame:
        df = dataframe

        # Keep the ATR(24) column: feature_engineering_standard reuses an existing
        # "atr" column for %-atr_pct, so removing it would silently change the
        # model input from ATR(24) to ATR(14) while keeping the same feature name.
        df["atr"] = ta.ATR(df, timeperiod=self.atr_window.value).ffill().bfill().fillna(1e-9)

        df = self.freqai.start(df, metadata, self)

        prediction = "&-s_target"
        if prediction not in df.columns:
            logger.warning("FreqAI produced no prediction column; emitting no signals.")
            df[prediction] = 0.0

        df[prediction] = pd.to_numeric(df[prediction], errors="coerce").fillna(0.0)

        if "do_predict" in df.columns:
            df["do_predict"] = pd.to_numeric(df["do_predict"], errors="coerce").fillna(0).astype(int)
        else:
            df["do_predict"] = 0

        ranked = df[prediction].rolling(
            self.rank_window, min_periods=self.rank_min_periods
        ).rank(pct=True)
        df["pred_rank"] = ranked.fillna(0.5)
        # 0.5 is outside both entry tails, but the explicit flag means the entry
        # rule cannot fire before the rank window has filled (e.g. after restart).
        df["predictions_ready"] = ranked.notna().astype(int)

        if ranked.notna().sum() == 0 and not getattr(self, "_warned_warmup", False):
            logger.warning(
                "No prediction history yet for %s; entries disabled until the rank "
                "window fills.", metadata.get("pair", "?")
            )
            self._warned_warmup = True

        return df

    def populate_entry_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["enter_long"] = 0
        df["enter_short"] = 0
        df["enter_tag"] = None

        rank = float(
            self.config.get("freqai", {}).get("model_kwargs", {}).get("entry_rank", self.entry_rank)
        )
        ready = (df["do_predict"] == 1) & (df["predictions_ready"] == 1)

        df.loc[ready & (df["pred_rank"] > rank), ["enter_long", "enter_tag"]] = (1, TAG_LONG)
        df.loc[ready & (df["pred_rank"] < 1.0 - rank), ["enter_short", "enter_tag"]] = (1, TAG_SHORT)
        return df

    def populate_exit_trend(self, df: DataFrame, metadata: dict) -> DataFrame:
        df["exit_long"] = 0
        df["exit_short"] = 0
        df["exit_tag"] = None

        # Secondary exit: leave as soon as the ranking is no longer favourable.
        df.loc[df["pred_rank"] < 0.5, ["exit_long", "exit_tag"]] = (1, "rank_fade")
        df.loc[df["pred_rank"] > 0.5, ["exit_short", "exit_tag"]] = (1, "rank_fade")
        return df
