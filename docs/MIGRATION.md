# Migration from the 2023/2024 layout

This repository was rewritten from scratch in December 2026. The old layout
copied five files into the `freqtrade` package and required patching
`freqai_interface.py`. That approach caused three problems at once: every
Freqtrade upgrade broke the install, the patched files were GPL-3.0 derivatives
that could not be relicensed, and users had to modify a third-party package to
try the repo out.

Nothing in `user_data/` requires patching Freqtrade any more.

## File mapping

| Old | New | Notes |
|---|---|---|
| `freqai_interface.py` | *deleted* | A stale copy of Freqtrade core. ~90% of the diff was version drift, not user changes. |
| `BasePyTorchRegressor.py` | *deleted* | Freqtrade already ships this class; import it instead. |
| `PyTorchModelTrainer.py` | `LSTMNetworkTrainer` in `user_data/freqaimodels/LSTMRegressor.py` | Rewritten against `PyTorchTrainerInterface`. |
| `PyTorchModelTrainer_v2.py` | same | The added `PyTorchLSTMTrainer` class was folded in. |
| `PyTorchLSTMModel*.py` | `LSTMNetwork` | The upstream LSTM example these derived from no longer exists. |
| `freqaimodels/PyTorchLSTMRegressor_v1..v4.py` | `user_data/freqaimodels/LSTMRegressor.py` | Four experimental versions collapsed into one supported model. |
| `strategies/*.py` (19 files) | `user_data/strategies/LSTMStrategy.py` | Kept the feature engineering and prediction logic; dropped the experiment branches. |
| `configs/*.json` (12 files) | `user_data/configs/config_lstm.json` | One validated config. **All contained live API credentials.** |
| `utils.py`, `run.sh` | *deleted* | Superseded by `scripts/`. |
| `backtest_results.txt`, `prediction_metrics.csv` | *deleted* | Stale outputs; backtest results belong in `user_data/backtest_results/`. |

The full history of every removed file remains in git, so nothing is lost.

## Bugs fixed during the rewrite

**`fit()` returned `None`.** In `PyTorchLSTMRegressor_v4` the `fit` method ended
with `return None`. Current Freqtrade treats a `None` model as a failed training
window and substitutes null predictions, so the model would run without error and
silently produce zeros for the entire backtest. `fit()` now returns a trainer
object.

**Fixed model path caused cross-pair contamination.** v4 saved weights to
`user_data/models/pytorch_lstm_v3_consolidated.pth`. With more than one pair in
the whitelist, each pair overwrote the previous pair's weights and `predict()`
then loaded whichever pair trained last. Persistence now goes through FreqAI's
per-pair path.

**Strategy index misalignment.** The patched `set_initial_historic_predictions`
used `strat_df["high"]` without resetting the index, so strategies that drop rows
could misalign prices against predictions. Uses the upstream implementation now.

**Removed train-queue guard.** `self.train_queue[0]` was called without checking
for an empty queue, raising `IndexError`. Uses the upstream implementation now.

**Slow target construction.** `create_target_T` looped over every row in Python.
The variable-horizon forward return is now built with one vectorised shift per
horizon value (20 shifts instead of one iteration per candle).

**NaN-unsafe z-scores.** `scipy.stats.zscore` drops NaNs, which broke index
alignment when assigned back to the frame. Replaced with NaN-preserving
arithmetic.

**Side effects removed.** The old strategy fetched the Fear & Greed index over
the network during backtests and wrote `prediction_metrics.csv` into the working
directory. Neither happens now.

## Issues found while validating against Freqtrade 2026.11

**Pickling identity failure.** FreqAI executes user models with
`importlib.util.spec_from_file_location()` and never registers them in
`sys.modules`. Pickle identifies a class as `"<module>.<name>"` and re-imports
the module to verify identity, so saving raised:

```
PicklingError: Can't pickle <class 'LSTMRegressor.LSTMNetworkTrainer'>:
               it's not the same object as LSTMRegressor.LSTMNetworkTrainer
```

The model now registers itself in `sys.modules` at the end of the file, so the
re-import resolves to the same class objects. Without this, `save_backtest_models`
and `continual_learning` both fail — the old repository never hit it only because
`save_backtest_models` was disabled and its model classes lived inside the
`freqtrade` package.

**Missing `xgboost` / `tensorboard` silently disables training.** FreqAI calls
`get_tb_logger()` before training, which imports `freqtrade.freqai.tensorboard`,
which imports `xgboost` and `tensorboard`. If either is absent the import raises,
FreqAI logs `Training <pair> raised exception ... skipping`, and the whole
backtest completes with all-zero predictions. There is no non-zero exit code.
Both packages are now in `requirements.txt`.

## Security: rotate your keys

The deleted configs contained live exchange credentials committed to a public
repository:

- Two Bybit API keys (prefixes `ouoWoL…` and `ZlGAAF…`)
- Exchange and UI passwords (prefixes `3D$m@…`, `freqps…`)

Full values are deliberately not reproduced here — they remain in git history and
in any clone or fork, which is precisely why they must be revoked rather than
merely deleted.

Deleting the files does **not** remove them from git history. Any clone, fork, or
cached copy still contains them. Revoke both API keys at the exchange and change
the passwords. Treat any key that has ever been in this repository as compromised.

New configs keep `key` and `secret` empty. Put real credentials in an untracked
file such as `user_data/configs/config_local.json`, which `.gitignore` excludes.
