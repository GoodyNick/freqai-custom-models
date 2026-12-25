# Status

**Last updated:** 2026-12-05
**Read this first.** Then `docs/HANDOFF.md` (where the last session left off),
`docs/AUDIT.md` (the verdict), `docs/DECISIONS.md` (why), `docs/INDEX.md` (what is
where).

---

## One line

The FreqAI strategy failed its out-of-sample gate and is parked. The repository's
real asset is the research and validation tooling, not the strategy.

## Verdict on the strategy

| Period | Regime | Trades | Net |
|---|---|---|---|
| 2025-03 → 2025-08 | bull (+23%) | 190 | +0.55% |
| 2025-09 → 2026-03 | bear (−47%) | 176 | +3.63% |
| 2026-04 → 2026-12 | bear (−25%) | 222 | **−2.43%** |

588 trades, +1.75% over 19 months. Gross negative on the final period. Deflated
Sharpe 0.003 with 65 trials. Top-5 trades exceed the entire net in every period.
Full audit: `docs/AUDIT.md`.

**Do not deploy. Do not tune it further.** The parameter optima move between
regimes; that is the definition of noise.

## What works today

| Component | State |
|---|---|
| `HorizonStrategy` + `TCNRegressor` | complete, causal, deterministic, audited |
| `scripts/audit_features.py` | proves no lookahead in features |
| `scripts/validate.py` | deflated Sharpe, bootstrap, cost decomposition |
| `scripts/research.py` | hypothesis grid in seconds |
| `scripts/preflight.py`, `health.py`, `run_paper.sh` | operational checks and dry-run launcher |
| `config_paper.json` | aligned to the audited configuration (dry-run only) |

## Parked work

| Project | Why parked | Next step when resumed |
|---|---|---|
| **DEX concentrated-liquidity LP** | current front-runner | feasibility study: pick 3 pools, model fees vs impermanent loss on public history |
| **Token-unlock shorts** | needs calendar data | obtain unlock calendar, run event study on perp returns |
| **Cross-sectional momentum + regime overlay** | needs engine | build 15–20 pair universe, weekly rebalance, gate on systemic stress index |
| **News/sentiment (GPTTrader)** | not backtestable as written; needs paid news + point-in-time archive | revisit only with AskNews or GDELT pipeline |
| **Repo split** | mechanical | see `docs/INDEX.md` for the proposed split |

## Next session brief (paste this)

> Work in `~/Dev/freqai-custom-models`. Read `AGENTS.md`, `docs/STATUS.md` and
> `docs/DECISIONS.md` first.
>
> Task: scope the DEX concentrated-liquidity feasibility study. Deliver a short
> written plan: which 3 pools, what range logic, how fee income and impermanent
> loss are computed from public data, and a pre-registered pass/fail gate. Do not
> build or backtest anything in this session.
>
> Constraints: no pushing. One working tree. Free data only.

## Open questions for the owner

1. How much capital is available for a DEX LP test, and on which chain?
2. Is a VPS with on-chain access acceptable, and can it hold keys safely?
3. Does the service track (validation/audits) start before or after the DEX
   study? It is the only path that earns without capital.

## Repository state

- Branch `main`, last commit `3607052`.
- **Uncommitted work exists** — `AGENTS.md`, this file, `DECISIONS.md`,
  `INDEX.md`, `AUDIT.md`, `STRATEGY.md`, `ROADMAP.md`, `LIVE.md`,
  `HorizonStrategy.py`, five configs and five scripts. Nothing has been pushed.
- `user_data/models/` holds **4.4 GB** of trained artifacts from parked
  experiments. They are reproducible and gitignored; deleting them is safe.
- `user_data/data/` 5.8 MB, `backtest_results/` 14 MB, `logs/` 6.3 MB — all
  gitignored.
