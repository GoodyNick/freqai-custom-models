# Index

Map of the repository. Status tags: **active** (in use), **research** (historical
evidence), **reference** (background reading), **parked** (waiting).

## Start here

| File | Status | What it is |
|---|---|---|
| `AGENTS.md` | active | invariants, commands, traps — read before working |
| `docs/STATUS.md` | active | current state and the next task |
| `docs/DECISIONS.md` | active | why each major choice was made |
| `docs/AUDIT.md` | active | the verdict on `HorizonStrategy` |
| `docs/INDEX.md` | active | this file |

## Documents

| File | Status | Contents |
|---|---|---|
| `README.md` | active | repository introduction and model overview |
| `docs/STRATEGY.md` | active | the complete trading design and its measured results |
| `docs/ROADMAP.md` | active | the path to robustness: costs, statistics, diversification |
| `docs/LIVE.md` | active | paper-trading runbook (Phase 5 validation only) |
| `docs/PERFORMANCE.md` | research | the full experimental record, including failures |
| `docs/MODELS.md` | reference | how LSTM/GRU/TCN work, and why these two |
| `docs/MIGRATION.md` | research | what the old repo did and which bugs were fixed |

## Strategies

| File | Status | Notes |
|---|---|---|
| `user_data/strategies/HorizonStrategy.py` | active | the audited strategy (parked, don't deploy) |
| `user_data/strategies/FreqAIStrategies.py` | research | `FreqAIStrategy` + two baselines used during research |

## Models

| File | Status | Notes |
|---|---|---|
| `user_data/freqaimodels/TCNRegressor.py` | active | causal dilated TCN, ordered quantile head, optional ridge hybrid |
| `user_data/freqaimodels/LSTMRegressor.py` | research | LSTM + optional ridge hybrid |

## Configs

| File | Purpose |
|---|---|
| `config_paper.json` | dry-run configuration, aligned to the audit |
| `config_horizon.json` | in-sample backtest (2025-03 → 2025-08) |
| `config_horizon_oos.json` | out-of-sample backtest (2025-09 → 2026-03) |
| `config_extended.json` | extended out-of-sample (2026-04 → 2026-12) — the deciding run |
| `config_multi.json`, `config_oos*.json`, `config_holdout.json`, `config_tcn.json`, `config_lstm.json` | research variants, kept for reproducibility |

## Scripts

| Script | Purpose |
|---|---|
| `audit_features.py` | proves features are causal and slice-independent |
| `validate.py` | gross/fees/net, edge vs cost, Sharpe, bootstrap, deflated Sharpe |
| `research.py` | hypothesis grid over horizon × feature set × target type |
| `skill.py` | model skill (IC, calibration) independent of trading rules |
| `analyze.py` | trading statistics from a result zip |
| `compare.py` | latest result per identifier, side by side |
| `verify.py` | model save/load contract checks |
| `preflight.py` | pre-deployment environment checks |
| `health.py` | runtime health checks |
| `run_paper.sh` | launch dry-run trading |
| `setup.sh`, `fetch_data.sh`, `backtest.sh` | environment, data, backtest helpers |

## Proposed repository split

The tree currently mixes four lifecycles. When it is convenient:

| Repo | Contents |
|---|---|
| `freqai-custom-models` | models, strategies, research tooling |
| `strategy-validation` | `validate.py`, `audit_features.py`, the skill, report template |
| `crypto-data` | ingestion and point-in-time storage for on-chain, derivatives, macro |
| `systemic-risk` | the cross-asset network / stress index product |

Rule: if two things would be committed on different days for different reasons,
they belong in different repositories.
