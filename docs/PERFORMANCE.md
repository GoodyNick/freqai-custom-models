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
