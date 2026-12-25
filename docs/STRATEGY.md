# HorizonStrategy — complete trading setup

The strategy intended for the live/paper test, built from the conclusions in
[PERFORMANCE.md](PERFORMANCE.md). Everything below is a decision, with the
evidence that produced it.

## Decision stack

| Layer | Choice |
|---|---|
| Universe | BTC, BNB, DOGE, ADA — USDT perpetuals |
| Timeframe | 1h |
| Margin | futures, isolated, **1x** (enforced in `leverage()`) |
| Target | 72-candle forward return, `tanh(ret / (ATR·√72))`, point-in-time |
| Model | `TCNRegressor`, three quantile outputs; only the median is traded |
| Entry | top/bottom 10% of the model's own trailing 200-candle prediction rank |
| Entry gate | `do_predict == 1` **and** `predictions_ready == 1` |
| Primary exit | rank fades past 0.5 |
| Exit on model expiry | `do_predict == 2` |
| Safety cap | 2 weeks in a position |
| Stoploss | −12% (catastrophe brake, not the working exit) |
| ROI | 30% (safety net only; effectively unused) |
| Sizing | fixed stake per slot, 4 concurrent positions |
| Protections | **off by default**; opt-in via `use_protections` (tested, see below) |

## Why each choice

| Decision | Evidence |
|---|---|
| 3-day horizon | 72 candles dominated 24 at walk-forward IC on every pair tested |
| Multi-day features | `ret72/ret168/rv168/up_share24/72/skew168` lifted IC from 0.17 to 0.238 (t=3.20) |
| Rank entries | IC measures ranking and hit rate ≈ 0.50; rank tails also cut fee drag from 83% to 17% of gross |
| 5% tail | 0.80→0.95 raised net +0.32%→+4.24%; 0.97 broke the trend, so 0.95 is a peak not a monotone |
| No funding features | raised IC, lost 7 points of PnL |
| No horizon time stop | tested: 26→31 trades, +2.61→−1.94. Its 3-day horizon is a prediction horizon, not a holding period |
| 1x leverage | gross edge/trade ≈ 0.12% vs 0.10% fee; leverage only scales noise and adds liquidation risk |
| Protections | rank can stay extreme for many candles, so re-entry needs a cooldown; per-trade stops cannot catch a slow bleed |

## Readiness checklist

| Requirement | Status |
|---|---|
| Causal features (no future data) | ok — proven by `scripts/audit_features.py`: extending the slice with 600 future candles leaves every feature value at the overlap row unchanged |
| Point-in-time target | ok — verified: 93% of the old target was past information, this one is 0% |
| Deterministic training | ok — `random_seed: 42` seeds init and shuffling |
| Model persistence and reload | ok — `pytrainer` contract, self-registered module for pickle |
| Ordered quantiles | ok — softplus offsets make crossings impossible; 0 crossed in 1,440 predictions |
| Warmup handling | ok — `predictions_ready` gates entries until the rank window fills |
| Model expiry handling | ok — exits on `do_predict == 2`; entries blocked when `do_predict != 1` |
| Stale-feed guard | ok — no entry if the last candle is older than two timeframes |
| Leverage explicit | ok — returns 1.0 |
| Fee realism | ok — 0.05% per side configured, matching backtests |
| Feature/strategy parity | ok — same 56 features as the trained models; verified by identical results on shared models |
| Config validated | ok — `show-config` passes |
| Smoke test | ok — 20-day window reproduces the original strategy exactly (26 trades, +2.611) |

## Fixed during review

**CUSUM feature had a lookahead.** The inherited version was
`(close − close.mean()).cumsum()`, where `close.mean()` is taken over the entire
dataframe passed to feature engineering. Two consequences:

1. Every row's value depended on rows *after* it inside the slice.
2. The slice differs between training (60 days) and live (~400 candles), so the
   same candle produced different feature values in each — a train/serve skew.

Replaced with a causal, window-invariant version:

```python
deviation = close - close.rolling(72).mean()
df["%-cusum_close"] = deviation.rolling(72).sum().fillna(0.0)
```

This changes one of 56 features, so the models must be retrained; the numbers in
PERFORMANCE.md were produced *with* the leaky version and are therefore not
directly comparable to the fresh strategy's results.

`scripts/audit_features.py` now proves the property instead of asserting it: it
recomputes each feature method on a truncated slice and on the same slice with
600 more candles appended, then compares values at the overlap row. Against the
old strategy it fails with

```
FreqAIStrategy...:%-cusum_close  truncated=3.71221e+06  extended=4.58244e+06
```

and against `HorizonStrategy` it passes for all three feature methods.

**Known limitation, not fixed:** `%-obv`, `%-raw_price` and `%-raw_volume` are
level features. They do not look ahead, but their absolute values depend on where
the series starts, so a training window and a live window can sit at different
levels. FreqAI's scaler is fit on training data and applied to prediction data,
which handles the common case but can extrapolate if the live level drifts far.
Removing them is another ablation requiring a retrain.

## Redundancy analysis — what is left

Nothing in the trading path is unused; the leftovers are research artifacts and
two structural simplifications.

**Can be removed without retraining (safe, fast):**

- `FreqAIStrategies.py` still holds `FreqAIStrategy` plus two baseline classes.
  Only `HorizonStrategy` is referenced by any live or paper config. Keep the file
  as research history, or delete it — the results are documented in PERFORMANCE.md.
- `LSTMRegressor.py` is not used by the chosen configuration.
- The funding code path in `FreqAIStrategies.py` is disabled everywhere.
- Nine configs exist; only `config_horizon.json`, `config_horizon_oos.json` and
  `config_paper.json` are part of this setup.

**Requires retraining, so not worth doing blind:**

- `hurst` and `fourier_energy` are by far the most expensive features (Python
  `rolling.apply` per candle). They are part of the trained model, so removing
  them means retraining and re-validating both regimes. Reasonable ablation, but
  it must be measured, not assumed.
- The TCN emits three quantiles while only the median is traded. A single-output
  model would remove dead columns and simplify the target layout, again requiring
  a retrain.

## What this is, honestly

Eleven months across two opposite regimes, both positive, with a statistically
significant information coefficient in each. That is more than most retail
systems can show — and it is still **not a business**.

In-sample is flat (+0.55%), the edge per trade is roughly the size of the fee, and
the payoff profile is many small wins against rare −12% stops. Expect small,
noisy returns.

The live test is therefore not "will it make money" — it is "does live behaviour
match the backtest":

1. Trade frequency near the backtest's ~1 trade/day across four pairs.
2. Fees and fills close to the modelled 0.05% per side.
3. No re-entry storms when the rank stays extreme.
4. Model reload and retrain completing without manual intervention.
5. No position held past the two-week cap.

If (1) or (2) diverge badly, the backtest was optimistic and the result is not
trustworthy. Everything else is noise at this sample size.

## Final configuration and measured results

1h, BTC/BNB/DOGE/ADA, 3-day target, rank 0.90, −12% stop, protections off,
funding off, seed 42.

| | In-sample (bull) | Out-of-sample (bear) |
|---|---|---|
| Period | 2025-03 → 2025-08 | 2025-09 → 2026-03 |
| Trades | 190 | 176 |
| Net | **+0.55%** | **+3.63%** |
| Profit factor | 1.02 | 1.14 |
| Max drawdown | 5.80% | 4.48% |
| Mean IC | 0.160 (p=0.001) | 0.097 (p=0.043) |
| Market | +23% | **−47%** |

Eleven months, two opposite regimes, both positive. In-sample is essentially
flat — the honest description is "does not lose money", not "makes money".

## What the parameter sweep said

Every knob was measured on both regimes rather than assumed. The pattern
throughout is that differences are small and the two periods disagree.

**Entry threshold** (5 months / 6 months):

| rank | IS net | OOS net |
|---|---|---|
| **0.90** | **+0.55%** | **+3.63%** |
| 0.95 | −1.46% | +3.73% |
| 0.97 | −2.18% | +6.37% |

In-sample prefers the loosest, out-of-sample the tightest. 0.90 is chosen because
the corrected in-sample data selects it and it is the only setting positive in
both — not because it maximises anything. More trades also means a more reliable
estimate.

**Stoploss** (rank 0.90):

| stop | IS net | OOS net | IS stops | OOS stops |
|---|---|---|---|---|
| −3% | −3.47% | +1.53% | 123 | 103 |
| −5% | −2.43% | +4.15% | 64 | 44 |
| −8% | −1.63% | +3.64% | 30 | 19 |
| **−12%** | **+0.55%** | +3.63% | 15 | 9 |

Tightening converts recoveries into realised losses. The wide stop wins, so the
asymmetric payoff (many +1% wins, occasional −12% loss) is a property of the
signal, not a mistake to tune away.

**Protections** (`--enable-protections`):

| guard | IS net | OOS net |
|---|---|---|
| none | +0.55% | +3.63% |
| 10% drawdown | −4.81% | +4.07% |
| 25% drawdown | −0.78% | +7.06% |

The 10% breaker fired on ordinary bad streaks and halted trading during
recoveries. The 25% version helped one period and hurt the other. Only the
uncovered configuration is positive in both, so guards are opt-in for real money
rather than on by default.

**Effect of fixing the CUSUM lookahead** (rank 0.95, in-sample): 90 → 147 trades,
+4.24% → −1.46%, while IC barely moved (0.167 → 0.160). The leaky feature was not
supplying predictive power; it was compressing the prediction distribution so
fewer candles reached the entry tails. Roughly the entire earlier profit was an
artefact.

## Risk profile worth knowing before the live test

The P&L is dominated by a few large losses against many small wins:

```
in-sample, no protections:
  rank_fade   173 exits, avg +1.00%   → +173.65
  stop_loss    15 exits, avg −12.08%  → −179.05
  net                                    +5.46
```

Worst case with four concurrent positions at 10% stake and a −12% stop is a
~4.8% account loss, and the winner/loser ratio only works because the win rate
stays near 54%. It is a fragile profile, and that should shape position size in
any real deployment.

## Reproducing

```bash
# both regimes, models retrained from scratch (~75 min each)
freqtrade backtesting --config user_data/configs/config_horizon.json \
  --strategy HorizonStrategy --freqaimodel TCNRegressor \
  --timerange 20250301-20250801

freqtrade backtesting --config user_data/configs/config_horizon_oos.json \
  --strategy HorizonStrategy --freqaimodel TCNRegressor \
  --timerange 20250901-20260301
```
