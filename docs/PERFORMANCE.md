# Performance log

An honest record of what these models do and do not do. Every number here is a
backtest, not live trading. Negative results are kept on purpose: a repo that
only ever shows a green equity curve is advertising, not evidence.

Reproduce any row with `scripts/analyze.py` (trading statistics) and
`scripts/skill.py` (model skill, independent of trading rules).

---

## 2025-03-18 → 2025-08-01 — **void**: target definition bug

| | Baseline TCN | Full TCN |
|---|---|---|
| Trades | 116 | 68 |
| Win rate | 27.6% | 33.8% |
| Profit factor | 0.73 | 0.85 |
| Net | −25.18 (−2.52%) | −10.13 (−1.01%) |
| Max drawdown | 4.11% | 3.20% |
| Long / short | +1.93 / −27.11 | +6.11 / −16.24 |
| Market change | +68.01% | +68.01% |

Both lost money while the market rose 68%. The filters halved the loss and cut
trades by 41%, but could not manufacture an edge.

**These numbers are void.** The model was not predicting the future.

### Why

The target was:

```python
future_change[i] = close[i + lookahead] - close[i]
target   = tanh( future_change.rolling(72).mean() / ATR )
```

`rolling(72)` spans the *previous* 72 rows. Row `i`'s window covers
`future_change[i-71 … i]`, and for `j = i-71` the price involved is about
`i-71+lookahead ≈ i-47` — already history. Roughly 5 of 72 terms were genuinely
forward-looking; the rest described realised moves.

Measured with `scripts/skill.py` and direct correlation:

```
corr(target, past 72-candle return)     +0.936
corr(target, future 24-candle return)   -0.530
IC(prediction, target)                  +0.620
IC(prediction, 24-candle forward return) -0.037
```

The label *was* past momentum. At this horizon past momentum mean-reverts, so
the model systematically bought strength and faded weakness. That explains the
pattern exactly: low validation loss, excellent in-sample IC, and heavy losses
concentrated on the short side of a rising market.

### Fix

Point-in-time forward return, no rolling over past rows:

```python
forward_return = close.shift(-horizon) - close          # horizon = 24
scale          = ATR * sqrt(horizon)
target         = tanh(forward_return / scale)
```

Trailing rows now carry `NaN` instead of being filled with `0`, so FreqAI drops
them. Verified: exactly 24 training points dropped per window, which is the
expected number and confirms the shift is aligned.

---

## 2025-03-18 → 2025-08-01, fixed target — no demonstrated edge

32 walk-forward windows, 7,344 observations.

| | Baseline TCN | Full TCN |
|---|---|---|
| Trades | 33 | 12 |
| Win rate | 51.5% | 41.7% |
| Profit factor | 0.67 | 0.79 |
| Net | −7.85 (−0.79%) | −1.40 (−0.14%) |
| Max drawdown | 1.46% | 0.34% |
| Long / short | +8.39 / −16.24 | +2.28 / −3.67 |
| Market change | +68.01% | +68.01% |

Model skill, measured per window:

| Metric | Value |
|---|---|
| Mean IC vs 24-candle forward return | **+0.0698** (sd 0.286) |
| Windows with IC > 0 | 19 / 32 |
| t / p | +1.38 / **0.178** |
| Mean directional hit rate | **0.497** |
| P(target < q10) | 14.7% |
| P(target > q90) | 27.3% |

**Verdict: no statistically significant edge.** p = 0.18, and the directional
hit rate is indistinguishable from a coin flip. The mean IC is positive, but its
spread across windows (sd 0.286) swamps the mean.

Two methodological notes worth keeping:

- **Pooled IC is misleading.** Concatenating all windows gives IC −0.039 while
  the per-window mean is +0.070. Windows have different prediction levels, so
  pooling inverts the rank relationship through Simpson's paradox. `skill.py`
  now reports the per-window mean, sd, t and p instead of encouraging the pooled
  number.
- **A higher win rate is not an edge.** Fixing the target raised the baseline win
  rate from 27.6% to 51.5%, but profit factor stayed below 1: the wins got
  smaller and the losses stayed large. Win rate alone would have looked like a
  large improvement.

Other observations:

- Trade count collapsed (116 → 33, and 68 → 12) because predictions cluster near
  zero once the label stops rewarding momentum.
- Shorts remain the main source of loss in a market that rose 68%.
- The upper quantile is still breached almost three times too often, so the
  interval is not yet trustworthy as a confidence filter.

### Next

1. Decide what the model should predict. Direction over 24 candles from OHLCV
   indicators looks close to unpredictable — an IC near zero is the expected
   result, not a tuning failure.
2. Consider targets with more structure than direction: volatility (strongly
   autocorrelated), relative returns between pairs, or funding/carry.
3. Do not tune strategy filters against a signal whose IC is not established.
   The void run already demonstrated that filters can halve a loss without
   creating an edge.

---

## Research round: longer horizon, richer features, rank-based entries

Following the points above, a research harness was built to test hypotheses in
seconds rather than 40-minute backtests (`scripts/research.py`).

### What changed

| Element | Before | After |
|---|---|---|
| Horizon | 24 candles (1 day) | **72 candles (3 days)** |
| Features | indicator set | **+ `ret72`, `ret168`, `rv168`, `up_share24`, `up_share72`, `skew168`** |
| Entry | prediction vs mean+std | **top/bottom 20% of its own trailing 200-candle rank** |
| Exit | quantile flip | **rank crosses 0.5** |

The rank-based entry follows from the measurement, not from intuition: the
information coefficient is a *ranking* statistic and the directional hit rate was
0.50, so betting on the sign of a prediction discards most of the signal.

### Result: a real but weak signal

Walk-forward, 32 windows, measured on the 72-candle forward return:

| Model | Trades | Net | PF | SQN | p-value | Max DD | mean IC | IC p |
|---|---|---|---|---|---|---|---|---|
| TCN | 74 | +3.53% | 1.50 | 1.16 | 0.250 | 1.54% | 0.170 | 0.017 |
| TCN + ridge hybrid | 65 | −0.42% | 0.95 | −0.14 | 0.886 | 3.60% | 0.200 | 0.011 |
| XGBoost (built in) | 61 | −0.93% | 0.87 | −0.34 | 0.733 | 3.06% | 0.193 | 0.006 |

The signal is genuine in the statistical sense — IC ≈ 0.17–0.20 with p ≤ 0.02,
positive in 23–25 of 32 windows — and it **generalises to a pair the research
never touched**: SOL/USDT at the same horizon gives mean IC +0.201 with 72% of
windows positive.

But **none of the strategies is statistically profitable**: Freqtrade's
profitability p-value is 0.25 for the best of them. A +3.53% return over five
months, with June alone contributing +43.33, is not distinguishable from luck.

### Two lessons worth more than the result

**Rank correlation is not profit.** The hybrid had the best IC (0.200) and the
worst PnL. XGBoost had better IC than the TCN (0.193 vs 0.170) and lost money
while the TCN made some. Between an IC and a PnL sits everything that actually
decides the outcome: which trades the threshold admits, holding period, and fees.
Do not rank models by IC alone.

**Model architecture is not the bottleneck.** Three quite different models
produce ICs inside 0.17–0.20 and PnLs of +3.5%, −0.4% and −0.9%. The differences
between them are inside the noise; the differences between *all of them and the
market* (+68%) are not. If the features and target carry only a thin edge, no
architecture recovers more.

### Honest conclusion

At a 1-hour timeframe, with OHLCV-derived features and a 3-day horizon, the
predictable component is real but too small to trade profitably after costs over
this five-month window. That is a property of the data and the horizon, not of
the implementation.

Shortcuts that were **not** taken, and why:

- Tuning `entry_rank`, stoploss or ROI against these five months. With ~30
  independent observations that fits noise, not structure.
- Re-running until a favourable month appears. June 2025 flatters every model
  here; selecting it would be the same mistake the original target made.
- Dropping the shorts. Shorts lose in all three models, but removing them after
  seeing the result is in-sample selection on a rising market.
