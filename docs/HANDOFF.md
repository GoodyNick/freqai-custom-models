# Handoff — 2026-12-05

## Where this session came from

An unintended fork of `ses_dcd2cb461ffeOLwxUU5Gye7Gj8`, moved into this repository
on 2026-12-05 so its history is filed under the project rather than an empty
default folder.

From now on, start sessions here:

```bash
cd ~/Dev/freqai-custom-models && opencode
```

Starting elsewhere means `AGENTS.md` is not loaded and relative paths break —
which is exactly what happened to this session for most of its life.

## What this session did

1. Built `HorizonStrategy` from the prior research: 3-day target, 49 features,
   rank-extreme entries, −12% stop.
2. Found and fixed a **lookahead in `%-cusum_close`** (whole-slice mean). In-sample
   fell from +4.24% to +0.55% while IC barely moved.
3. Measured every parameter on both regimes: rank, stop width, protections.
   Kept −12% stop, made protections opt-in, chose rank 0.90.
4. Built the validation layer: `scripts/audit_features.py`,
   `scripts/validate.py` (deflated Sharpe, bootstrap, cost decomposition).
5. Ran the pre-registered gate on eight unseen months (Apr–Dec 2026):
   **−2.43%, PF 0.92, negative gross before fees → FAIL.**
6. Organized the repository: `AGENTS.md`, `STATUS`, `DECISIONS`, `INDEX`, `AUDIT`.

## State of the tree

- Branch `main` at `3607052`. **Nothing committed, nothing pushed.**
- Uncommitted: `AGENTS.md`; `docs/{STATUS,DECISIONS,INDEX,AUDIT,STRATEGY,ROADMAP,LIVE}.md`;
  `HorizonStrategy.py`; five configs; `scripts/{audit_features,validate,preflight,health}.py`;
  `scripts/run_paper.sh`; modifications to `README.md`, `.gitignore`, `FreqAIStrategies.py`.
- `user_data/models/` = **4.4 GB** of artifacts from parked experiments. Gitignored,
  reproducible by retraining, safe to delete.
- No processes running.

## Decisions waiting on the owner

1. Make one local commit (no push) so the organized state is a checkpoint.
2. Delete the 4.4 GB of model artifacts.
3. Split the repository — proposed in `docs/INDEX.md`, recommended later.

## Next task

See the brief in `docs/STATUS.md` → "Next session brief". In short: **scope the
DEX concentrated-liquidity feasibility study, do not build it.**

## Do not repeat

- Do not tune or redeploy `HorizonStrategy`. It failed its gate; the parameter
  optima move between regimes.
- Do not run a second session against this working tree.
- Do not quote a result without the checks listed in `AGENTS.md`.
