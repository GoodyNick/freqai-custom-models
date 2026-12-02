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

## Current status — fixed target, insufficient sample

Four walk-forward windows (2025-03-05 → 2025-03-25), 960 observations:

| Metric | Value | Reference |
|---|---|---|
| IC vs target | +0.053 | was +0.620 (leak removed) |
| IC vs 24-candle forward return | +0.049 | standard error ≈ 0.032 |
| Mean IC per window | −0.045 | |
| Windows with IC > 0 | 2 / 4 | |
| Directional hit rate | 48.8% | 50% is chance |
| P(target < q10) | 5.5% | ideal 10% |
| P(target > q90) | 28.5% | ideal 10% |

**Verdict: no demonstrated edge.** The label fix is validated — the target is no
longer trivially predictable — but four windows cannot separate +0.049 from zero,
and the per-window ICs disagree in sign (−0.183 to +0.072).

The quantile calibration is one-sided: the upper bound is breached almost three
times more often than it should be, meaning the model under-predicts upside. The
lower bound is correspondingly over-cautious, so the width filter is less
protective than it appears.

### Next

1. A 5-month walk-forward (≈32 windows) to get enough windows to judge the sign.
2. Re-check calibration; if the upper quantile stays biased, investigate the
   `tanh` compression or an asymmetric loss weighting.
3. Do not tune strategy filters against a signal whose IC is not yet established.
   Filters cannot fix an absent edge — this run proved that.
