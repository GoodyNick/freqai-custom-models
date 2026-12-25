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

---

## Multi-pair baseline and the cost ceiling

BTC+ETH produced 74 trades and p=0.25 — underpowered. Four pairs (BTC, BNB, DOGE,
ADA at 1h) produce 4× the independent bets, and 64 walk-forward windows:

| | Value |
|---|---|
| Trades | 159 |
| Mean IC | +0.167 (t=3.74, **p<0.001**, 41/64 windows positive) |
| Net | +3.25 USDT (+0.32%) |
| Profit factor | 1.01 |
| Max drawdown | 4.16% |

The signal is now statistically unambiguous — and the strategy still makes
nothing. Decomposing the P&L explains why:

| | Value |
|---|---|
| Gross, before fees | +18.93 |
| Fees | −15.69 (**83% of gross**) |
| Net | +3.25 |

Gross edge per trade is ~0.12%; round-trip fee is ~0.10%. The edge and its cost
are the same size, so the strategy is a coin flip that pays commission.

### Trading only the extremes

Since the information coefficient measures *ranking*, the edge should be
concentrated in the tails. Testing that directly, holding the models fixed:

| entry_rank | trades | net | gross | fees | fee share of gross | PF | SQN | p |
|---|---|---|---|---|---|---|---|---|
| 0.80 | 159 | +0.32% | 18.93 | 15.69 | 83% | 1.01 | 0.06 | 0.954 |
| 0.90 | 109 | +2.43% | 35.04 | 10.79 | 31% | 1.14 | 0.45 | 0.652 |
| **0.95** | **90** | **+4.24%** | **51.33** | **8.93** | **17%** | **1.28** | **0.83** | **0.409** |
| 0.97 | 88 | +3.15% | — | — | — | 1.21 | 0.63 | 0.533 |

Two things to note. Gross profit **rises** as the threshold tightens, so this is
not merely cost reduction — the signal really is concentrated in the extreme 5%.
And the trend breaks at 0.97, which is the difference between a real optimum and
"more is better". Tuning stopped at 0.95 for that reason.

At 0.95: 4 of 6 months positive, July +4.77 (the month that killed earlier
versions), max drawdown 2.41%. Still not significant (p=0.409), and still uneven:
DOGE −23.85, BNB +32.05, BTC +23.30, ADA +10.90; longs +55.6, shorts −13.2.

### Adding funding rate

Funding measures positioning and crowding — information price cannot express.
Walk-forward IC with and without it, per pair:

| Pair | Price only | + Funding | Δ |
|---|---|---|---|
| ADA | 0.214 | 0.348 | +0.134 |
| SOL | 0.225 | 0.300 | +0.075 |
| DOGE | 0.185 | 0.261 | +0.076 |
| BNB | 0.274 | 0.292 | +0.018 |
| XRP | 0.135 | 0.151 | +0.016 |
| ETH | 0.092 | 0.093 | +0.001 |
| BTC | 0.234 | 0.205 | −0.029 |

Mean +0.042, positive on 5 of 7 pairs. Implementation note: funding is not part
of OHLCV, so it is loaded from the local futures data file and aligned by
timestamp. That makes the strategy no longer pure-OHLCV, and a live deployment
would need `ccxt.fetchFundingRateHistory` instead of the file.

**But it made the traded result worse.** Same 4 pairs, same threshold, 61
features instead of 56:

| | No funding | With funding |
|---|---|---|
| Trades | 90 | 126 |
| Net | **+4.24%** | **−3.22%** |
| Profit factor | 1.28 | 0.87 |
| Max drawdown | 2.41% | 7.19% |
| Mean IC | 0.167 | 0.176 |
| IC p | <0.001 | 0.001 |

Better IC, much worse PnL. Funding is therefore opt-in
(`freqai.model_kwargs.use_funding`, default false) and kept as a research option
rather than part of the baseline.

### The pattern that keeps repeating

Three separate changes now — the ridge hybrid, XGBoost, and funding features —
each **raised** information coefficient and **lowered** realised profit:

| Change | IC | Net |
|---|---|---|
| TCN baseline | 0.170 | +3.53% |
| + ridge hybrid | 0.200 | −0.42% |
| XGBoost instead of TCN | 0.193 | −0.93% |
| + funding features | 0.176 | −3.22% |

IC differences of 0.01–0.03 are inside the noise for trading purposes. Realised
PnL is decided by which specific trades the threshold admits, not by the average
rank correlation. Any future decision in this repo should be made on PnL and
drawdown, using IC only to confirm that a signal exists at all.

---

## Out-of-sample: 2025-09-01 → 2026-03-01 (bear market)

Everything above used March–August 2025, a bull market. This test uses six
months the strategy never saw, in the opposite regime:

| Pair | Buy and hold |
|---|---|
| ADA | −65.1% |
| DOGE | −55.8% |
| ETH | −55.3% |
| BTC | −38.1% |
| BNB | −28.4% |

The configuration was frozen: 1h, 3-day target, top/bottom 5% rank entries,
funding off, 4 pairs, nothing retuned on the result.

| Run | Pairs | Trades | Net | PF | Max DD | Mean IC | IC p |
|---|---|---|---|---|---|---|---|
| In-sample (bull) | BTC/BNB/DOGE/ADA | 90 | **+4.24%** | 1.28 | 2.41% | 0.167 | <0.001 |
| Out-of-sample (bear) | BTC/BNB/DOGE/ADA | 107 | **−1.84%** | 0.90 | 7.71% | 0.083 | 0.064 |
| Out-of-sample (bear) | ETH/SOL/XRP (held out) | 110 | **+0.10%** | 1.00 | 7.07% | 0.098 | 0.052 |

Market change over the out-of-sample window: −46.9% and −54.4% respectively.

### What survived

**The edge is not a bull-market artifact.** Mean IC stayed positive on every
pair in the opposite regime (0.21–0.26 measured with a gradient-boosted model,
0.08–0.10 measured with the TCN), and the direction split inverted correctly:
in the bear market shorts earned +4.2% and +6.6% while longs lost, the mirror
image of the bull-market result. A long-biased artifact could not do that.

**It is not a way to lose money in a crash.** Roughly flat while the market fell
47–54% is a ~45-point relative gain, with 7% drawdown.

### What did not survive

**Absolute profitability.** −1.84% on the tuned pairs, +0.10% on the held-out
pairs. Neither is a return worth trading.

**The information coefficient halved** — 0.167 in-sample, 0.083 out — and its
significance fell to the margin (p=0.052–0.064). The effect is real but weaker
outside the period the design was developed in.

**The TCN generalises worse than a tree on this problem.** Measured on the same
out-of-sample window, a gradient-boosted model scored IC 0.21–0.26 (p<0.01) per
pair while the TCN scored 0.083. So a meaningful part of the out-of-sample
weakness is model choice, not signal.

### Honest summary

Across two opposite regimes the strategy behaves like a weak, genuine
market-neutral edge: positive in a bull, slightly negative in a bear, always far
better than holding. That is a research result, not a business.

The next decision should be made on out-of-sample PnL, not IC.

### Model ranking flips between regimes

Same four pairs, same out-of-sample window, only the model changed:

| Period | TCN | XGBoost |
|---|---|---|
| In-sample (bull, Mar–Aug) | **+3.53%** | −0.93% |
| Out-of-sample (bear, Sep–Mar) | −1.84% | **+2.48%** |

The ranking reverses. Combined with the earlier finding that the ridge hybrid
had the best IC and the worst PnL, this is strong evidence that differences
between these models are noise at this signal strength — neither is reliably
better, and choosing between them after seeing one period is overfitting.

### The feature-count clue

A deliberate mismatch turned up by accident. The fast harness, using about 15
features on the same out-of-sample window, measured IC 0.21–0.26 per pair
(p<0.01). The FreqAI strategy, using 56 features derived from the same data,
measured 0.075 (p=0.057).

Same period, same target, same underlying information — a five-fold difference
in measured skill, and the only substantive change is how many redundant columns
the model is given. `indicator_periods_candles: [10, 20]` combined with
`include_shifted_candles: 2` produces 56 columns from about 20 distinct
quantities, and the extra copies appear to hurt generalisation rather than help
it.

That is the most promising remaining lead in this repo: the problem may be
feature bloat, not model architecture. A slim configuration is being tested on
the out-of-sample window; results are recorded below when available.

**It was not feature bloat.** Same out-of-sample window, same model, features cut
from 56 to 23 (`indicator_periods_candles: [10]`, `include_shifted_candles: 0`):

| Features | Trades | Net | PF | Mean IC | IC p |
|---|---|---|---|---|---|
| 56 | 107 | −1.84% | 0.90 | 0.083 | 0.064 |
| 23 | 107 | **−6.10%** | 0.72 | 0.091 | 0.030 |

The information coefficient barely moved (0.083 → 0.091) and the traded result
got much worse. So the harness-versus-strategy gap is **not** explained by
redundant columns; something else in the difference between the two pipelines is
responsible, and it remains unresolved. Recording it as an open question is more
honest than pretending the lead paid off.

---

## Overall verdict

Across two opposite regimes, three models and four feature configurations, the
consistent picture is:

**There is a real signal.** Information coefficient is positive in both regimes
and on every pair tested, including pairs never used to design anything. It is
not a bull-market artifact — the direction split inverts correctly when the
market turns.

**It is too weak to trade at 1h.** Gross edge per trade is about 0.12%; the
round-trip fee is about 0.10%. Across a five-month sample the strategy returns
roughly nothing in absolute terms, while beating a falling market by ~45 points.
That is a good research result and a bad product.

**Model and feature choices do not rescue it.** TCN, XGBoost, a ridge hybrid and
a 23-feature variant all land within a few points of each other, and their
ranking flips between periods. Time spent choosing among them is time spent
fitting noise.

What would actually change the outcome, in order of leverage:

1. **Cost per trade.** Maker-only entries and exits, or a fee tier, move the
   round trip from 0.10% toward 0.04%. At this edge size that is worth more than
   any model improvement measured here.
2. **Fewer, larger, higher-conviction trades.** Tightening rank entries from 0.80
   to 0.95 already raised net from +0.32% to +4.24% by concentrating on the tails.
   Extending the holding period has the same effect on fee drag and has not been
   tested yet.
3. **A different edge.** Direction over three days from OHLCV is close to the
   limit of what this data contains. Volatility, carry and relative value remain
   untested here and are more likely to pay than further work on this signal.

None of the numbers above justify live trading. They justify a baseline that is
honest about being one.


---

## Measurement fix addendum (2026-12-18)

An independent audit found label-overlap leakage in the research harness:
training labels extended 72h into each test window, and FreqAI configs set
`label_period_candles: 24` against the 72-candle target. Fixes: 72-candle
purge in the harness walk-forward, `label_period_candles: 72` in all
configs, removal of a non-causal CUSUM feature (full-dataframe mean) and
raw price/volume/OBV level features, no `bfill` anywhere, block-bootstrap
significance for window ICs, and a causality test that symmetric TCN
padding would fail.

Effect: 7-pair mean IC falls 0.161 → 0.119 purged (−26%); BTC 0.205 →
0.157. The signal remains positive on all 7 pairs and in both eras
(era means 0.121 / 0.122), so the verdict above stands with a smaller
effect size. A predeclared horizon-matched trading test (12h decisions,
72h holds, rank 0.95, taker fees + funding) then failed its gate in both
eras (net expectancy −0.33% / −1.12% per trade; gross also negative):
rank-extreme entries do not monetise the IC, and no cell in the bounded
24-cell set was net-positive in the bear era. Dry-run is not justified
on this signal as traded here.
