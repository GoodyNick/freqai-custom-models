# FreqAI Custom Models

A small collection of self-contained [FreqAI](https://www.freqtrade.io/en/stable/freqai/)
models for [Freqtrade](https://www.freqtrade.io/), each in a single file you can
drop into `user_data/freqaimodels/`. Nothing is copied into the `freqtrade`
package, so everything survives Freqtrade upgrades and stays within the GPL-3.0
licence boundary.

LSTM ships today. GRU, TCN and Transformer variants follow the same pattern —
see [Extending](#extending).

> **Not affiliated with or endorsed by the Freqtrade or FreqAI projects.**
> Freqtrade is GPL-3.0 software; the name and logo are trademarks of the project.

## What this is

| File | Role |
|---|---|
| `user_data/freqaimodels/LSTMRegressor.py` | LSTM model, trainer and FreqAI adapter in one file |
| `user_data/strategies/LSTMStrategy.py` | Feature engineering, target definition, entry/exit rules |
| `user_data/configs/config_lstm.json` | Working configuration (no credentials, dry-run) |

The model predicts a volatility-normalised forward-return score in `[-1, 1]`.
The strategy trades when that score clears a dynamic threshold derived from its
own rolling distribution and agrees with short-term trend.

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

# 2. backtest
freqtrade backtesting \
  --config user_data/configs/config_lstm.json \
  --strategy LSTMStrategy \
  --freqaimodel LSTMRegressor \
  --timerange 20250601-20251001
```

`--freqaimodel LSTMRegressor` is required. FreqAI resolves it to
`user_data/freqaimodels/LSTMRegressor.py`.

Scripts wrapping both steps live in `scripts/`.

## Configuration

All model knobs are under `freqai` in `config_lstm.json`:

| Key | Default | Meaning |
|---|---|---|
| `model_kwargs.window_size` | 24 | lookback candles fed to the LSTM |
| `model_kwargs.hidden_dim` | 64 | LSTM hidden size |
| `model_kwargs.num_lstm_layers` | 2 | stacked LSTM depth |
| `model_kwargs.dropout_percent` | 0.2 | dropout between layers |
| `model_training_parameters.learning_rate` | 5e-4 | AdamW learning rate |
| `model_training_parameters.n_epochs` | 30 | max epochs (best validation weights are restored) |
| `model_training_parameters.loss_function` | `smooth_l1` | `smooth_l1`, `mse`, or `mae` |
| `model_training_parameters.trainer_kwargs.batch_size` | 64 | minibatch size |
| `train_period_days` / `backtest_period_days` | 60 / 10 | walk-forward window sizing |
| `fit_live_predictions_candles` | 100 | window for prediction mean/std |

## Design notes

**Alignment.** Predictions are produced one-per-row of the feature dataframe.
`make_windows()` left-pads the sequence so a windowed model still returns the
same number of rows it was given. Training and inference share that function, so
there is no train/serve skew.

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
and select it with `--freqaimodel <ClassName>`. Reuse `make_windows()` and
`LSTMNetworkTrainer` by copying them into the new file — FreqAI loads models by
file path, so cross-file imports are not reliable there.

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
