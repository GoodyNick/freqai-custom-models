# Decisions log

Append-only. One entry per decision, newest last. Each entry states the decision,
the reason, and the evidence — so a future session does not have to reconstruct
it from chat.

---

## 2026-12-02 — Rewrite the repo as a `user_data` plugin

**Decision:** stop copying files into the `freqtrade` package. Models live in
`user_data/freqaimodels/` and are resolved by path.

**Why:** patched core files broke on every upgrade and were unlicensable
derivatives of GPL-3.0 code.

**Evidence:** the old repo shipped a 1,053-line copy of `freqai_interface.py`;
~90% of its diff against upstream was version drift, not user changes.

## 2026-12-02 — Register the model module in `sys.modules`

**Decision:** each model file self-registers at the bottom.

**Why:** FreqAI loads user models by path without registering them; pickle's
identity check then fails and models cannot be saved at all.

**Evidence:** `PicklingError: Can't pickle <class 'LSTMRegressor.LSTMNetworkTrainer'>`.

## 2026-12-02 — Replace the target

**Decision:** label = point-in-time forward return over a fixed horizon.

**Why:** the original target averaged forward changes over a trailing 72-candle
window, so ~67 of its 72 terms described the past.

**Evidence:** label vs past +0.94, vs future −0.53; IC 0.62 against the label,
−0.037 against realised return. After the fix: −0.02 / +0.985.

## 2026-12-02 — Add a quantile TCN; keep LSTM

**Decision:** ship both models, trade the TCN.

**Why:** the TCN is parallel, stable, and its ordered quantiles make uncertainty
expressible.

**Evidence:** none of the models differed materially in PnL. Architecture was not
the bottleneck — recorded but not decisive.

## 2026-12-03 — Measure models on PnL, not IC

**Decision:** rank models and configs by net profit and drawdown.

**Why:** four changes raised IC and lowered PnL (ridge hybrid 0.200 IC / −0.42%,
XGBoost 0.193 / −0.93%, funding 0.176 / −3.22%).

**Evidence:** see `docs/PERFORMANCE.md`.

## 2026-12-03 — Trade only the prediction-rank extremes

**Decision:** enter top/bottom 10% of the model's own trailing 200-candle rank.

**Why:** IC is a ranking metric and directional hit rate was ≈0.50; a threshold on
the raw prediction discarded the ordering. Concentrating also cut fee drag.

**Evidence:** fee share of gross fell 83% → 17% as the threshold tightened;
0.80 → 0.95 moved net from +0.32% to +4.24% *before* the lookahead fix.

## 2026-12-03 — Reject funding features

**Decision:** funding is opt-in, default off.

**Why:** it raised IC on 5 of 7 pairs (mean +0.042) and made the traded result
worse (−3.22% vs +4.24%).

## 2026-12-03 — Accept that the signal is regime-robust

**Decision:** proceed to a live-candidate build.

**Why:** out-of-sample on a −47% bear market returned +3.63% and the direction
split inverted correctly (shorts earned, longs lost).

## 2026-12-03 — Fix the CUSUM lookahead

**Decision:** `%-cusum_close` becomes a rolling deviation, not a whole-slice mean.

**Why:** every row depended on future rows and on slice start, which differs
between training and live.

**Evidence:** in-sample fell from +4.24% to +0.55% while IC barely moved
(0.167 → 0.160) — the leak was compressing predictions, not predicting.

## 2026-12-03 — Keep −12% stop, disable protections by default

**Decision:** wide stop; cooldown/drawdown guards opt-in.

**Why:** tighter stops (−3/−5/−8%) were worse in both regimes. The 10% drawdown
breaker fired on ordinary bad streaks and cost ~5 points; 25% helped one period
and hurt the other.

## 2026-12-05 — **Strategy fails the out-of-sample gate**

**Decision:** do not deploy. Park the strategy.

**Why:** eight unseen months (Apr–Dec 2026) returned −2.43% with **negative gross
profit before fees**, PF 0.92. Deflated Sharpe 0.003 with 65 trials; bootstrap
intervals straddle zero in all three periods; five trades account for more than
the entire net in every period.

**Evidence:** `docs/AUDIT.md`.

## 2026-12-05 — Next research candidates, in order

1. **DEX concentrated-liquidity LP** — latency-tolerant, uses DeFi knowledge,
   testable with free public pool data.
2. **Token-unlock shorts** — calendar-known supply events, near-zero capital,
   orthogonal to price signals.
3. **Cross-sectional momentum with a cross-asset regime overlay** — the one idea
   with a live hint in our own data (relative 24h return, IC 0.184, p=0.006).

**Also:** the validation toolkit is the sellable asset; the strategy is not.
