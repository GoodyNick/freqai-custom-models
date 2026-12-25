> **Project status — read `docs/STATUS.md` first.**
> The strategy in this repo was audited and **failed** its out-of-sample gate
> (`docs/AUDIT.md`). This is currently a research and validation toolkit, not a
> deployable system. Nothing here should be traded live.

# FreqAI Custom Models

A small collection of self-contained [FreqAI](https://www.freqtrade.io/en/stable/freqai/)
models for [Freqtrade](https://www.freqtrade.io/), each in a single file you can
drop into `user_data/freqaimodels/`. Nothing is copied into the `freqtrade`
package, so everything survives Freqtrade upgrades and stays within the GPL-3.0
licence boundary.

Two models ship today — an LSTM and a quantile TCN. GRU and Transformer variants
would follow the same pattern; see [Extending](#extending).

> **Not affiliated with or endorsed by the Freqtrade or FreqAI projects.**
> Freqtrade is GPL-3.0 software; the name and logo are trademarks of the project.

## What this is

| File | Role |
|---|---|
| `user_data/freqaimodels/LSTMRegressor.py` | LSTM model, trainer and FreqAI adapter in one file |
| `user_data/freqaimodels/TCNRegressor.py` | Dilated causal TCN with an ordered quantile head |
| `user_data/strategies/FreqAIStrategies.py` | Three strategies: full-fat, and one baseline per model |
| `user_data/configs/config_lstm.json` | Configuration for the LSTM (point estimate) |
| `user_data/configs/config_tcn.json` | Configuration for the TCN (quantile output) |

Both models predict a volatility-normalised forward-return score in `[-1, 1]`.
The strategy trades when that score clears a dynamic threshold derived from its
own rolling distribution and agrees with short-term trend. With the TCN it also
requires the predicted interval to be tight.

## Models

| | LSTM | TCN |
|---|---|---|
| Shape of the past | recurrent, sequential | dilated causal convolutions, parallel |
| Receptive field | `window_size` candles (default 24) | `1 + 2(k−1)(2^L − 1)` candles (61 at L=4, 125 at L=5; two convs per block) |
| Output | one point estimate | 0.1 / 0.5 / 0.9 quantiles |
| Training | sequential, less stable | parallel, residual + LayerNorm |
| Target columns | `&-s_target` | `&-s_down`, `&-s_target`, `&-s_up` |
| Strategy rule | crosses a dynamic threshold on the point estimate | enters while the pessimistic bound stays positive, exits when it flips |

The quantiles are ordered by construction, not by hope: the head emits
`base`, `base − softplus(a)`, `base + softplus(b)`, so `q_low ≤ q_med ≤ q_high`
holds for any input. A crossing cannot corrupt the threshold logic.

The TCN's quantile width is what the strategy uses to skip entries when the model
is unusually uncertain — something a point estimate cannot express.

Note on triggers: a quantile series is smooth, so an *absolute crossing*
(`q10` crossing zero) fires only a handful of times per month and produces almost
no trades. The strategy therefore treats the quantiles as **levels** and lets the
exit condition do the work.

See [Models compared](docs/MODELS.md) for the reasoning behind these choices.

## Strategies

All three strategies share the same feature engineering and target definition, so
differences between them come only from the trading rule.

| Class | Pairs with | Rule |
|---|---|---|
| `FreqAIStrategy` | either model | volume, trend, confidence and interval-width filters |
| `BaselineLSTMStrategy` | LSTM | long if prediction > 0, short if < 0, exit on flip |
| `BaselineTCNStrategy` | TCN | long while `q10` > 0, short while `q90` < 0, exit on flip |

The baselines exist for **measurement, not profit**. If the full strategy beats
its baseline, the filters earn their complexity. If the baseline beats the full
strategy, they don't — and you need to know that before tuning anything.

```bash
# baseline TCN, same config, different strategy
freqtrade backtesting \
  --config user_data/configs/config_tcn.json \
  --strategy BaselineTCNStrategy \
  --freqaimodel TCNRegressor \
  --timerange 20250401-20250501
```

`--strategy` overrides the `strategy` key in the config file.

## Install

Requires Python 3.11–3.13.

```bash
cd ~/Dev/freqai-custom-models
python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
# CPU-only torch keeps the environment small; drop the index flag for CUDA
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Or use `uv`, which is faster:

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install freqtrade datasieve xgboost tensorboard
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
```

`xgboost` and `tensorboard` are not optional in practice: FreqAI imports
`freqtrade.freqai.tensorboard` before training starts, and if that import fails
it skips training and reports zero predictions instead of raising. `scripts/setup.sh`
installs the full set.

## Use

```bash
# 1. fetch history (futures data to match the config)
freqtrade download-data \
  --config user_data/configs/config_lstm.json \
  --timeframe 1h --trading-mode futures --timerange 20240101-

# 2a. backtest the LSTM (point estimate)
freqtrade backtesting \
  --config user_data/configs/config_lstm.json \
  --strategy FreqAIStrategy \
  --freqaimodel LSTMRegressor \
  --timerange 20250601-20251001

# 2b. backtest the TCN (quantile output)
freqtrade backtesting \
  --config user_data/configs/config_tcn.json \
  --strategy FreqAIStrategy \
  --freqaimodel TCNRegressor \
  --timerange 20250601-20251001
```

`--freqaimodel` is required and resolves to
`user_data/freqaimodels/<Name>.py`. The strategy is shared; the config decides
whether it emits one target column or three.

Scripts wrapping both steps live in `scripts/`, e.g.

```bash
STRATEGY=FreqAIStrategy FREQAIMODEL=TCNRegressor \
  CONFIG=user_data/configs/config_tcn.json bash scripts/backtest.sh
```

## Analysis

```bash
python scripts/analyze.py                  # newest result
python scripts/analyze.py path/to/result.zip
python scripts/compare.py                  # latest result per identifier, side by side
```

`analyze.py` prints headline statistics (profit factor, expectancy, Sharpe,
drawdown, market change), then a monthly breakdown, per-pair and long/short
splits, and an exit reason table. Trades shown by month make it obvious whether
an edge is stable or comes from one good week.

`compare.py` puts every identifier side by side and reports gross profit before
fees, because fee drag has repeatedly been the difference between a positive and
a flat result here.

## Model skill

```bash
python scripts/skill.py tcn-demo
```

Trading statistics can look acceptable while the model predicts nothing. This
measures the model directly: it reconstructs the target from candles, joins it to
the saved backtest predictions, and reports the Spearman information coefficient
against the *realised forward return*, the directional hit rate, and quantile
calibration.

Run it **before** backtesting. An IC near zero means no amount of strategy tuning
will help, and it takes seconds instead of the ~40 minutes a full walk-forward
costs.

Current results, including a fixed target bug that made the label 93% past
information, are recorded in [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — including
out-of-sample results in a bear market that the design never saw. Short version:
the signal is real, it survives a regime reversal, and it is still too weak to
trade profitably at 1h after fees.

## Paper trading

```bash
python scripts/preflight.py user_data/configs/config_paper.json   # must pass
bash scripts/run_paper.sh                                        # dry-run, no keys needed
python scripts/health.py                                         # is it alive and sane?
```

`docs/LIVE.md` is the runbook: what to expect in the first 72 hours (including
~2.5 days of intentional silence while the rank warm-up completes), how to read
the logs, and the checklist that must be satisfied before any real money is used.

The paper config replicates the validated configuration exactly — same pairs,
target, threshold and fee — so that any divergence between paper and backtest is
attributable to execution rather than to new rules.

## Research harness

```bash
python scripts/research.py
```

Tests a grid of feature sets, horizons and target types (absolute vs relative)
with a FreqAI-like walk-forward, reporting per-window information coefficient in
seconds rather than the ~40 minutes a full backtest costs.

This is how the 3-day horizon and the multi-day feature set were found. The
originally reported BTC h=72 mean IC of 0.238 was inflated by label overlap:
training labels reached 72h into the test window. With a 72-candle purge the
same setup measures mean IC 0.157 over 39 windows (27/39 positive,
block-bootstrap p=0.005; 7-pair mean 0.119). The conclusion — a real but weak
signal, not enough to trade profitably after costs — is unchanged and is
written up in `docs/PERFORMANCE.md`.

## Configuration

LSTM-specific keys:

| Key | Default | Meaning |
|---|---|---|
| `model_kwargs.window_size` | 24 | lookback candles |
| `model_kwargs.hidden_dim` | 64 | LSTM hidden size |
| `model_kwargs.num_lstm_layers` | 2 | stacked depth |
| `model_kwargs.dropout_percent` | 0.2 | dropout between layers |
| `model_training_parameters.loss_function` | `smooth_l1` | `smooth_l1`, `mse`, or `mae` |

TCN-specific keys:

| Key | Default | Meaning |
|---|---|---|
| `model_kwargs.quantile_head` | `true` | emit three target columns instead of one |
| `model_kwargs.window_size` | 64 | lookback candles |
| `model_kwargs.num_channels` | 32 | channels in the first block (doubles per level, capped at 256) |
| `model_kwargs.num_levels` | 5 | number of dilated blocks; receptive field `1+2(k−1)(2^L−1)` (125 at defaults; `window_size=64` truncates the effective field to 64) |
| `model_kwargs.kernel_size` | 3 | convolution width |
| `model_kwargs.dropout_percent` | 0.1 | dropout inside each block |

Shared:

| Key | Default | Meaning |
|---|---|---|
| `model_training_parameters.learning_rate` | 5e-4 | AdamW learning rate |
| `model_kwargs.random_seed` | `42` in both configs | seeds init and shuffling; `null` for nondeterministic runs |
| `model_training_parameters.n_epochs` | 30 | max epochs (best validation weights are restored) |
| `model_training_parameters.trainer_kwargs.batch_size` | 64 | minibatch size |
| `train_period_days` / `backtest_period_days` | 60 / 10 | walk-forward window sizing |
| `fit_live_predictions_candles` | 100 | window for prediction mean/std |

## Design notes

**Alignment.** Predictions are produced one-per-row of the feature dataframe.
`make_windows()` left-pads the sequence so a windowed model still returns the
same number of rows it was given. Training and inference share that function, so
there is no train/serve skew.

**Causality.** The TCN pads on the left only. Symmetric padding — the default in
most TCN implementations — leaks future candles into earlier positions and
inflates backtest results. `scripts/verify.py` asserts that changing the latest
candle changes the output, which fails loudly if padding regresses.

**Quantile ordering.** The TCN head cannot emit crossed quantiles because the
offsets are passed through `softplus` and applied as `base ± offset`. Ordering is
structural, not a post-processing sort.

**Persistence.** `save()` stores `{"pytrainer": trainer}` and
`load_from_checkpoint()` returns the trainer, matching what
`freqtrade.freqai.data_drawer` expects. `fit()` returns a trainer object — never
`None`, which would send FreqAI down its null-prediction path.

**Determinism.** DataLoader shuffling is enabled for training only; validation
and inference preserve order.

**Pickling.** FreqAI imports user models by file path without registering them in
`sys.modules`, which breaks pickle's identity check. This file registers itself
at the bottom so `save()` and `load_from_checkpoint()` work. Do not delete that
block when copying code out of this file.

## Extending

To add a model, drop a new self-contained file into `user_data/freqaimodels/`
and select it with `--freqaimodel <ClassName>`. Copy `make_windows()`, the
trainer, and the `sys.modules` registration block from an existing file —
FreqAI loads models by file path, so cross-file imports are not reliable.

If the model outputs something other than a single value per row, add a
`quantile_head`-style switch to the strategy so it emits one target column per
output, in order.

## Licence and commercial use

This repository is GPL-3.0 because it is designed for and imports GPL-3.0
Freqtrade. In practice:

- **Selling services is unrestricted.** Integrating a custom model, auditing a
  strategy, or building a backtest for a client is not distribution.
- **Distributing this code** means recipients get the source under GPL-3.0.
  That is intended: the public repository is the funnel.
- **Do not copy files into `freqtrade/`.** That is what makes the old versions of
  this repo unmaintainable — see `docs/MIGRATION.md`.

## Disclaimer

Educational and research software. Backtested performance is not indicative of
future results. Do not run live without independent validation.
