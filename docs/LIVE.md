# Paper trading runbook

Running the strategy against live market data with simulated money. No API keys
are required: dry-run only needs public market data.

## What runs

| | |
|---|---|
| Strategy | `HorizonStrategy` |
| Pairs | BTC, BNB, DOGE, ADA (USDT perpetuals, Binance) |
| Timeframe | 1h |
| Target | 3-day forward return, predicted every candle |
| Entry | top/bottom 10% of the model's own trailing 200-candle prediction rank |
| Exit | rank fades past 0.5, model expiry, 2-week cap, or −12% stoploss |
| Stake | 100 USDT per trade, 4 slots on a 1000 USDT paper wallet |

Audited result — see `docs/AUDIT.md`:

| Period | Regime | Net |
|---|---|---|
| 2025-03 → 2025-08 | bull (+23%) | +0.55% |
| 2025-09 → 2026-03 | bear (−47%) | +3.63% |
| 2026-04 → 2026-12 | bear (−25%) | **−2.43%** |

**The audit verdict is FAIL** against the pre-registered gate. This runbook is for
Phase 5 of `docs/ROADMAP.md` — validating that live behaviour matches the
backtest — not a signal to deploy capital. The edge has not cleared costs on data
the design never saw.

## Before starting

```bash
python scripts/preflight.py user_data/configs/config_paper.json
```

It checks config safety, data history and freshness, exchange reachability,
clock sync, disk space and the model save/load round trip. It exits non-zero on
anything that would stop the bot behaving sensibly. Do not skip it; three of
those checks have already caught real failures in this repo.

## Start

```bash
bash scripts/run_paper.sh
```

Logs go to `user_data/logs/paper.log`. The bot stays in the foreground of that
script; use `tmux` or `screen` if you want to detach.

## What to expect in the first 72 hours

**Training first.** At startup FreqAI trains one model per pair over the last 60
days. XGBoost takes seconds per pair; the TCN takes roughly a minute.

**Then a silent warm-up.** `pred_rank` is a rolling percentile over the last 200
predictions with a minimum of 60. Until 60 predictions exist the rank sits at the
neutral 0.5 and nothing will fire. At one prediction per hour that is **about
2.5 days with zero trades**. This is correct behaviour, not a fault.

**First trades after that.** Expect roughly 1 trade per day across four pairs —
0.9–1.2 per day in the audited periods.

## Daily checks

```bash
tail -50 user_data/logs/paper.log          # errors, retrains, entries
grep -c "Entering" user_data/logs/paper.log
```

What healthy looks like:

- one retrain per pair per day, roughly on the hour
- no repeated `Could not find model` or `Training ... raised exception` lines
- `do_predict` toggling; if the model rejects every candle, the feature
  distribution has drifted away from the training window

## Known limitations

- **No slippage or queue modelling.** Dry-run fills limit orders at their price
  if the candle trades through it. Live fills will be worse. Treat paper results
  as an upper bound.
- **Fees are pinned at the taker rate (0.05% per side).** Conservative if the
  limit entries actually fill as maker.
- **Daily retrain, static horizon.** The model adapts every 24 hours over a
  60-day window. It has no regime detector; a structural break will show up as a
  run of losses, not as an early warning.
- **No funding or order-flow data** in the deployed configuration.
- **One machine, no failover.** If it stops, no trades happen; nothing else
  breaks.

## Stop and restart

Stop the process. Models and historic predictions persist under
`user_data/models/<identifier>/`, so a restart resumes with the most recent model
rather than retraining from scratch, unless it has expired.

## Going to real money — the checklist

Do not shortcut these:

1. **Clear the audit gate first** (`docs/AUDIT.md`): positive *gross* profit in at
   least two unseen regimes, edge per trade ≥ 2× round-trip cost, deflated Sharpe
   > 0.95, and top-5 trades under 50% of net. The current verdict is FAIL on
   gross and on significance.
2. At least **three months of paper results** consistent with the backtest
   distribution, including a losing month you did not explain away.
2. Run on a **VPS outside Iran** for uptime and latency, and because exchange
   access from inside the country is fragile.
3. API key with **trade permission only**, no withdrawal, IP-whitelisted.
4. Start at **1/10th** of the intended size, and verify the first ten fills
   against the paper assumptions.
5. Add a **kill switch** and confirm the drawdown protection actually triggers.
6. Re-run the fee analysis on real fills. At the current edge, a 0.02% change in
   round-trip cost moves the annual result more than any model change measured
   in this project.
7. Sort out tax and legal treatment before scaling, not after.
