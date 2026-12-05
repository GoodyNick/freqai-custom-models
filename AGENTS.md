# AGENTS.md — freqai-custom-models

Instructions for any agent or session working in this repository. Read
`docs/STATUS.md` for the current task and `docs/DECISIONS.md` for why things are
the way they are.

## What this repository is

Research, implementation and validation tooling for crypto strategies built on
Freqtrade/FreqAI. It contains two shipped models (LSTM, TCN), three strategies,
a research harness, and an audit toolkit.

**It is not a profitable system.** The flagship strategy (`HorizonStrategy`) was
audited and failed its out-of-sample gate — see `docs/AUDIT.md`. The repository is
valuable as an instrument, not as a product.

## Hard invariants

1. **Never push to a remote.** Local commits only, and only when explicitly
   asked. The owner is deliberately not publishing yet.
2. **One session per working tree.** Two agents editing this directory at once
   has already overwritten a config. Parallel work goes in a worktree, never a
   second session on the same tree.
3. **Every feature must be causal.** Run `python scripts/audit_features.py`
   after touching feature engineering. It proves values do not change when the
   slice is extended.
4. **Labels must be point-in-time.** A label correlates strongly with the future
   and ≈0 with the past. The original target was 93% past information (+0.94 past,
   −0.53 future) and invalidated weeks of work.
5. **Never quote a result without**: gross before fees, fee share of gross,
   per-window IC (never pooled), deflated Sharpe with a trial count, and a
   bootstrap interval.
6. **PnL and drawdown decide, not IC.** Four separate changes raised IC and
   lowered net profit in this repo.
7. **Costs are 10 bps round trip** unless a config says otherwise. Any result
   whose edge per trade is within 1.5× that is a commission-paying coin flip.

## Commands

```bash
# environment
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install freqtrade datasieve xgboost tensorboard
uv pip install torch --index-url https://download.pytorch.org/whl/cpu

# validation
python scripts/audit_features.py            # feature causality
python scripts/verify.py                    # model save/load contracts
python scripts/validate.py --latest oos-1h  # deflated Sharpe, bootstrap, costs
python scripts/analyze.py                   # newest backtest, monthly/pair splits
python scripts/compare.py                   # latest result per identifier

# experiments
python scripts/research.py                  # hypothesis grid, seconds per cell
freqtrade backtesting --config user_data/configs/config_horizon.json \
  --strategy HorizonStrategy --freqaimodel TCNRegressor \
  --timerange 20250301-20250801
```

## Layout

| Path | Purpose |
|---|---|
| `user_data/freqaimodels/` | model + trainer + adapter, one file each |
| `user_data/strategies/` | `HorizonStrategy` is the current one; `FreqAIStrategies` is research history |
| `user_data/configs/` | one config per experiment; `config_paper` is the dry-run one |
| `scripts/` | research, validation and analysis tooling |
| `docs/` | see `docs/INDEX.md` |

## Known traps — each cost hours to discover

- **`custom_stoploss` is a trailing stop.** It is evaluated relative to the
  current rate every candle. A fixed ATR stop written there produced 318 trailing
  exits at −27%.
- **`freqai.purge_old_models` deletes model directories.** Setting it to 2 means
  every follow-up experiment retrains for ~75 minutes. Set 64 when iterating.
- **FreqAI downloads training data itself on live start**
  (`download_all_data_for_training`), covering `train_period_days` up to *now*.
  Manual `download-data` is only needed for backtests.
- **`&-s_target` is a label name, not a prediction** in the research strategies.
  The prediction is the model output attached to the same column.
- **Pooled IC inverts sign.** Concatenating windows gave −0.039 while the
  per-window mean was +0.070 (Simpson's paradox). Always per-window.
- **Protections can destroy edge.** A 10% drawdown breaker fired on ordinary
  bad streaks and cost ~5 points in-sample.
- **Tighter stops are worse here.** −3%/−5%/−8% all underperform −12%, because
  they convert recoveries into realised losses.

## Working style

- State the session's single deliverable in one sentence before starting.
- End the session with a short handoff note: decided / rejected / next.
- If something surprises you, write it into `docs/DECISIONS.md` immediately —
  not into the chat, where it will be forgotten.
