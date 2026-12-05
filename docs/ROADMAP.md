# Roadmap: from a fragile baseline to a robust book

This is the milestone document. It records what we learned, why it matters, and
the order in which to close the gaps — with a gate at each step so we stop
investing in things the data does not support.

---

## 1. Where we are

`HorizonStrategy`, 1h, BTC/BNB/DOGE/ADA, 3-day target, rank 0.90, −12% stop:

| | In-sample (bull, 5 mo) | Out-of-sample (bear, 6 mo) |
|---|---|---|
| Net | +0.55% | +3.63% |
| Profit factor | 1.02 | 1.14 |
| Sharpe | 0.14 | 0.80 |
| Max drawdown | 5.80% | 4.48% |
| Mean IC | 0.160 (p=0.001) | 0.097 (p=0.043) |
| Gross per trade | 12.7 bps | 30.5 bps |
| Fees as share of gross | **77%** | 32% |

Two opposite regimes, both positive, signal statistically significant in each.
That is a real research result and not yet a tradeable one.

---

## 2. Findings, ranked by how much they taught us

**1. The label was 93% past information.** The original target averaged forward
changes over a trailing 72-candle window, so ~67 of its 72 terms described moves
that had already happened. It correlated +0.94 with the past 72-candle return and
−0.53 with the actual forward return. The model learned past momentum, which
mean-reverted, and the strategy lost money while in-sample IC read 0.62.

*Lesson: an information coefficient is only as meaningful as the label it is
measured against. Always ask what the label correlates with before trusting a
model.*

**2. Information coefficient and profit diverge, repeatedly.** Three independent
changes raised IC and lowered PnL:

| Change | IC | Net |
|---|---|---|
| TCN baseline | 0.170 | +3.53% |
| + ridge hybrid | 0.200 | −0.42% |
| XGBoost instead of TCN | 0.193 | −0.93% |
| + funding features | 0.176 | −3.22% |

*Lesson: rank correlation is not profit. Between an IC and a PnL sit the trade
threshold, the holding period and the fee. Rank models on net PnL and drawdown;
use IC only to confirm a signal exists.*

**3. Costs were 77–83% of gross profit.** At rank 0.80, fees consumed 83% of the
gross edge and the strategy netted +0.32%. The edge per trade was 12.7 bps against
a ~10 bps round trip. Tightening to rank 0.95 cut trades and lifted net to +4.24%
— not by finding better trades, but by paying fewer commissions.

*Lesson: at this signal strength, execution is not an optimisation, it is half the
business.*

**4. A second lookahead hid in a feature.** `%-cusum_close` subtracted the mean of
the entire dataframe, so each row depended on future rows and on where the slice
started. Fixing it took the in-sample result from +4.24% to −1.46% while IC barely
moved (0.167 → 0.160) — the leaky feature was not predicting anything, it was
compressing predictions so fewer candles reached the entry tails.

*Lesson: most of the earlier profit was an artefact. Feature causality must be
proven, not assumed; `scripts/audit_features.py` now does.*

**5. The edge survives a regime reversal.** The out-of-sample window fell 47% while
the strategy returned +3.63%, and the direction split inverted correctly — shorts
earned, longs lost, the mirror of the bull-market behaviour. A long-biased
artefact cannot do that.

*Lesson: this is the strongest evidence we have. Regime-out-of-sample testing is
the minimum bar, not a bonus.*

**6. Model ranking flips between regimes.** TCN beat XGBoost in-sample (+3.53% vs
−0.93%) and lost to it out-of-sample (−1.84% vs +2.48%). Neither is reliably
better.

*Lesson: at this signal strength, architecture differences are noise. Stop
searching models.*

**7. Parameter sweeps disagree across regimes.** Rank 0.90 wins in-sample, 0.97
wins out-of-sample. Tightening the stop from −12% to −3% makes things worse in
both. The "best" threshold is not a stable property of the market.

*Lesson: pre-commit parameters; treat any knob whose optimum moves between periods
as noise and choose the setting that is positive in both.*

**8. Risk overlays destroyed edge.** The 10% drawdown breaker fired on ordinary bad
streaks — eight −12% stops on 10% stakes is a ~10% account move — and halted
trading during recoveries, costing ~5 points in-sample. At 25% it helped one
period and hurt the other.

*Lesson: a guard is a hypothesis like any other and must be measured. A protection
that cannot fire is theatre; one that fires on normal variance is a tax.*

**9. Freqtrade's `custom_stoploss` is a trailing stop.** Passing a fixed ATR-based
distance produced 318 trailing exits at −27%. Implementation details decide
results as much as ideas do.

*Lesson: read the execution semantics of the framework before trusting the label
you give your own logic.*

**The single most instructive pair is 1 and 4.** Two separate lookaheads, each
producing plausible-looking profit, each found only by measurement. That is the
failure mode that kills retail quant systems, and we now have tooling that catches
it.

---

## 3. Diagnosis: three deficits

**Cost deficit.** Fees are 77% of gross in-sample. The signal is real and roughly
fee-sized; execution decides whether that becomes profit.

**Statistical deficit.** We have run roughly 50–100 variants. Bailey and López de
Prado show the expected maximum Sharpe from pure noise rises with the number of
trials: ~0.77 at 10 trials, ~1.06 at 50, ~1.34 at 250. Our out-of-sample Sharpe
of 0.80 sits at or below that threshold. Harvey, Liu and Zhu argue for a t-stat
threshold near 3.0 rather than 2.0 for exactly this reason. Our labels also
overlap by 72 candles, so the effective sample is far smaller than the row count
suggests.

**Diversification deficit.** One signal, four highly correlated crypto-beta pairs,
one timeframe, one venue. Any single-edge book with a Sharpe below 1 is fragile
by construction.

The implication: **the route to robustness is not a better version of this
signal.** It is cheaper execution, honest statistics, and more independent bets.

---

## 4. The path

Each phase has a gate. If a gate fails, stop and reconsider rather than proceed.

### Phase 0 — Measurement infrastructure (2–3 days)

*Why first: without this, every later result is uninterpretable.*

- **Trial log.** Record every variant tested, its parameters and its result. We
  cannot compute a deflated Sharpe without the count.
- **Deflated Sharpe Ratio and PBO** on the daily return series, with effective-N
  estimated from the correlation of trial returns (not raw count).
- **Purged, embargoed walk-forward.** With 72-candle labels, adjacent train/test
  rows overlap. Add a 72-candle purge and embargo.
- **Extend the out-of-sample window** to 2026-12. We currently stop in March 2026;
  the data exists.

*Gate: report the deflated Sharpe of the current strategy. Expect it to be
borderline or negative. If it is, everything downstream is about creating a new,
better-evidenced edge rather than polishing this one.*

### Phase 1 — Execution and cost (3–5 days)

*Why: the largest measured lever. Halving the round trip from 10 to 4 bps takes
in-sample from +0.55% to ~+1.67% and out-of-sample from +3.63% to ~+4.68% without
touching the model.*

- Post-only limit entries; limit exits; keep market orders only for stops.
- Model fill probability honestly. A limit that never fills is not free alpha —
  measure the fill rate and the adverse selection of non-fills.
- Re-run both regimes with maker assumptions and report net.

*Gate: does the strategy remain positive in both regimes with maker fills, and does
realised fill rate in paper trading match the assumption?*

### Phase 2 — Label and execution alignment (1–2 weeks)

*Why: our label asks "what is the 3-day return", but we trade with a stop, a
rank-fade exit and a two-week cap. The label does not describe the trade.*

- **Triple-barrier labels**: profit barrier, stop barrier at −12%, time barrier.
  Labels become "did this trade work", which is what the strategy actually bets on.
- **Meta-labeling**: keep the primary model for direction, add a secondary
  classifier for "will this bet be profitable", used to veto and size. The
  published evidence is that it reliably lifts profit factor in most instruments
  but rarely manufactures a deflated edge on its own — treat it as precision, not
  salvation.

*Gate: does the triple-barrier version beat the return-label version on net PnL and
deflated Sharpe in both regimes?*

### Phase 3 — Risk sizing (3–5 days)

*Why: cheap, robust, and independent of signal quality.*

- Size each position inversely to ATR so risk per trade is constant.
- Cap portfolio-level volatility rather than counting positions.
- The literature (Man Group / Harvey et al.) finds volatility targeting improves
  Sharpe for risk assets and, more reliably, thins the left tail and reduces
  drawdown. Expect better drawdown, not free return.

*Gate: lower max drawdown at equal or better net. If Sharpe falls materially, the
edge lives in the volatility exposure and that must be acknowledged.*

### Phase 4 — Diversification (3–6 weeks)

*Why: this is where a Sharpe below 1 becomes a portfolio above 1. Three modest,
uncorrelated edges beat one optimised weak edge.*

In rough order of expected value:

1. **More pairs.** Ten to twenty liquid perps instead of four. Cheap, immediate
   variance reduction, and the signal already generalises across pairs.
2. **Second timeframe.** The same logic at 4h is a semi-independent stream.
3. **Cross-sectional relative value.** Predict BTC-vs-ETH style relative returns
   rather than absolute direction. Removes market beta, which is the dominant
   variance term.
4. **Funding cross-section.** Long low-funding, short high-funding perps. Recent
   research on 2023–2026 data finds the delta-neutral carry headline Sharpe is
   largely an artefact of near-zero funding volatility, with net carry decaying to
   roughly nothing by 2026 — but the *cross-sectional* factor survived
   out-of-sample at a modest Sharpe (~0.4). Treat as a diversifier, not a core.

*Gate: portfolio Sharpe and correlation matrix. If the new streams are correlated
above ~0.5 with the existing one, they are not diversification.*

### Phase 5 — Live validation (4+ weeks, paper)

*Why: the backtest cannot tell us about fills, latency, model reload or exchange
behaviour.*

- Run `HorizonStrategy` in dry-run with the frozen config.
- Compare realised trade frequency, fill rate and cost per trade against the
  backtest.
- Expect ~1 trade/day across four pairs. Systematic deviation means the backtest
  is optimistic.

*Gate: realised cost per trade within 20% of the modelled 4–10 bps, and behaviour
matching the backtest. Only then consider capital.*

---

## 5. Go / no-go

Before any real capital, require all of:

1. **Deflated Sharpe > 0.95** with the true trial count and effective-N.
2. **Positive net in both regimes** with realistic maker fills.
3. **Portfolio, not single-signal**, with pairwise correlation < 0.5 across
   streams.
4. **Max drawdown < 10%** at the intended position size.
5. **Paper trading matches** backtest frequency and cost.

If (1) cannot be reached, the honest conclusion is that this is a research
platform, not a strategy — and that is still worth having, because it is the
instrument that keeps telling the truth.

---

## 6. What not to do

- **More architecture search.** Six models and four feature configurations all
  landed inside the noise band. The marginal information is exhausted.
- **More threshold tuning.** The optimum moves between regimes; that is the
  definition of noise.
- **Adding features without a hypothesis.** Funding raised IC and lost money. A
  feature is a hypothesis about a mechanism, not a column to add.
- **Trusting a pooled IC.** Pooling across windows inverted the sign once already
  (Simpson's paradox); report per-window means.
- **Skipping the trial log.** Every experiment after this point is only meaningful
  if we can deflate for it.

---

## 7. References

- Bailey, D. and López de Prado, M. — *The Deflated Sharpe Ratio* (2014).
- Harvey, C., Liu, Y. and Zhu, H. — *…and the Cross-Section of Expected Returns*
  (2016): suggest t > 3.0.
- López de Prado, M. — *Advances in Financial Machine Learning* (2018):
  triple-barrier labeling, meta-labeling, purged CV.
- Harvey, C. et al. (Man Group) — *The Impact of Volatility Targeting* (2018).
- Recent crypto carry research on 2023–2026 funding data: delta-neutral carry
  headline Sharpe is largely a low-volatility artefact; the cross-sectional
  funding factor is the surviving, modest edge.
