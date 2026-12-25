# Strategy audit — HorizonStrategy

**Verdict: FAIL**
**Tier:** statistical · **Period audited:** 2025-03-01 → 2026-12-01 · **Date:** 2026-12-05
**Instrument:** BTC/BNB/DOGE/ADA perps, 1h · **Model:** TCNRegressor · **Trials:** 65

## Summary

The strategy was built from a statistically real signal: a 3-day forward-return
predictor with per-window IC of 0.16 that survives a bull/bear regime reversal and
transfers to instrument pairs never used in design. It fails anyway. On the final
eight months of data it never saw, gross profit before fees was negative
(−3.82 USDT), net was −2.43%, and the signal's ranking quality stayed high
(IC 0.166, p<0.001) while the traded result did not. That dissociation is the
finding: we have a measurable predictor whose translation into trades is not
profitable at this horizon, threshold and cost.

The verdict follows the pre-registered gate — positive net, PF > 1.05, drawdown
< 10% over the unseen period — set before the run. It missed on net and PF.

## Evidence

| Check | Result | Reading |
|---|---|---|
| Reproduced on stated inputs | yes | seeded training and frozen config reproduce trades exactly |
| Feature causality | clean | `scripts/audit_features.py` passes; extending the slice 600 candles changes no feature value |
| Lookahead CLI | not completed | `freqtrade lookahead-analysis` retrains the whole model set per iteration; impractical with FreqAI. Direct causality proof used instead |
| Label vs past / future | **−0.020 / +0.985** | legitimate point-in-time label (the original was +0.94 / −0.53) |
| Trades | 190 / 176 / 222 | usable with caution |
| Gross before fees | +24.18 / +53.72 / **−3.82** | third period negative before any cost |
| Fees | 18.72 / 17.38 / 20.51 | 77% / 32% / n-a of gross |
| Net | +5.46 / +36.34 / **−24.33** | +0.55% / +3.63% / **−2.43%** |
| Market over same periods | +23% / −47% / −25% | strategy beat the market in all three |
| Per-window IC | 0.160 / 0.097 / **0.166** | p=0.001 / 0.043 / <0.001; positive in 64%, 62%, 61% of windows |
| Deflated Sharpe (N≈56–65) | **0.012 / 0.040 / 0.003** | not evidence after accounting for the search |
| Bootstrap 95% CI on daily mean | straddles zero in all three | no demonstrated edge |
| Top-5 trades as share of net | 1150% / 200% / 286% | **remove 5 trades and every period is negative** |
| ±20% parameter perturbation | OOS positive under all four | no cliff, but in-sample flat-to-negative under all four |

## What this means

We found something real. The model ranks future 3-day returns better than chance,
that ability survived a market that halved, and it showed up on pairs the design
never touched. That is a genuine research result and it took two removed lookaheads
and a rewritten target to get there.

But a real signal is not a tradeable one. In the final unseen period the strategy
lost money before fees were even applied, and across all three periods five trades
account for more than the entire profit. The edge per trade — 13 bps in one regime,
31 bps in another, −2 bps in the third — sits at or below the 10 bps round trip.
This is a commission-paying coin flip with a fat right tail.

## Fixes, ranked by expected value

1. **Align the label with the execution.** We predict a 3-day return but trade with
   a −12% stop, a rank-fade exit and a two-week cap. Triple-barrier labeling
   (profit barrier / stop barrier / time barrier) makes the label describe the
   actual trade, and meta-labeling can veto low-quality signals. This is the
   highest-leverage research change because the current label and the trade do not
   describe the same event.
2. **Cut the round trip from 10 to 4 bps** with post-only limit entries and
   modelled fill rates. It would not have saved the extended period on its own
   (gross was already negative), but it is a prerequisite for any version of this
   signal to clear costs.
3. **Stop optimising this signal; build a portfolio.** Three modest, uncorrelated
   edges beat one optimised weak edge. The candidates, in order of evidence:
   more pairs, a second timeframe, cross-sectional relative value, and the funding
   cross-section factor.

## What would change the verdict

All of the following, measured on data not used to design the strategy:

- Positive **gross** profit across at least two unseen regimes, not merely positive net.
- Edge per trade at least 2× the modelled round-trip cost.
- At least 150 trades per regime.
- Deflated Sharpe > 0.95 using the true trial count, with bootstrap intervals
  excluding zero.
- No single-trade concentration: top 5 trades account for less than 50% of net.

## Limitations

- Backtest only; no live execution data. Fill rates, latency and stop slippage are
  modelled, not observed.
- Eight months is one regime, not a full cycle.
- The trial count (65) is approximated by the number of backtest result files, and
  undercounts informal exploration. If anything the true deflation is harsher.
- `freqtrade lookahead-analysis` was not completed for the reason above; the
  causality audit covers the feature layer but is not a substitute for the full
  CLI check.

## Combined record

| Period | Regime | Trades | Net |
|---|---|---|---|
| 2025-03 → 2025-08 | bull (+23%) | 190 | +0.55% |
| 2025-09 → 2026-03 | bear (−47%) | 176 | +3.63% |
| 2026-04 → 2026-12 | bear (−25%) | 222 | **−2.43%** |
| **Total** | two regimes | **588** | **+1.75%** on 1000 USDT over 19 months |

+1.75% over nineteen months, with five trades carrying more than all of it, is not
a return. It is the signature of a thin edge being consumed by costs.

## Decision

**Do not deploy.** Not because the signal is fake — it is not — but because the
traded edge has not cleared costs in three periods, is not significant after
multiple-testing correction, and depends on a handful of outliers.

The next investment should be Phase 2 of `docs/ROADMAP.md` (label/execution
alignment) and Phase 4 (diversification), not another model or threshold.

## Reconciliation with `docs/LIVE.md`

`docs/LIVE.md` predated this audit and described the earlier configuration. It has
now been updated to match the audited strategy:

- strategy `FreqAIStrategy` → `HorizonStrategy`
- entry percentile 5% → **10%** (rank 0.90)
- exits now list model expiry and the two-week cap alongside rank fade and the stop
- the headline figures replace the old +4.24% claim with the three audited periods
- the real-money checklist now begins with the audit gate from this document

Its operational content — preflight checks, warm-up expectations, daily checks,
deployment cautions — was sound and is retained. `scripts/run_paper.sh` now
defaults to `HorizonStrategy`, and `scripts/preflight.py` was already
strategy-agnostic.

The earlier `+4.24%` bull-market figure should not be quoted anywhere: it was
produced before both lookahead defects were found and fixed.
