# Models: what they are, and why these two

A short, practical reference for choosing a FreqAI model. Written for people who
want to backtest crypto, not train ResNets.

## The built-ins, in plain terms

| Family | How it learns | Mental model |
|---|---|---|
| **XGBoost / LightGBM** | Gradient-boosted decision trees | A committee of if-then rules. Each tree fixes the previous trees' mistakes. |
| **Random forest** (`XGBoostRF`, `SKLearnRandomForest`) | Many trees, averaged | Same idea without boosting; smoother, less prone to chasing outliers. |
| **MLP** (`PyTorchMLPRegressor`) | Dense layers | A flexible curve fitter with no notion of order. |
| **Transformer** (`PyTorchTransformerRegressor`) | Attention over a window | Learns which past candles matter, weighted by relevance. |
| **RL** (`ReinforcementLearner`) | Trial and error against a reward | Learns a policy, not a prediction. Hard to make stable on noisy data. |
| **CatBoost** | — | **Removed from FreqAI in December 2025.** Usable only via a custom model. |

FreqAI derives every one of these from `feature_engineering_*` plus
`include_shifted_candles`. That last setting is the important one: it copies
features at several lags, because trees and MLPs have no memory.

## What the tree models lack for crypto price series

**They cannot extrapolate.** A tree's output is a step function bounded by the
labels it saw in training. Fit on 60 days of ±3% daily moves and the next regime's
±8% moves get clipped to the top bin. This is not a tuning problem; it is what a
piecewise-constant function is.

**Memory is a hyperparameter, not a property.** Context comes from shifted columns,
so the model sees at most `max_shift` candles, and pays for it in dimensionality.
This repo's example produces 50 features from 10 indicators because of periods
and shifts.

**No uncertainty.** Every built-in regressor emits a single number under MSE or
MAE. Crypto is heteroskedastic: the same predicted magnitude means something very
different in calm and stressed markets, and the model has no vocabulary for it.

**Threshold fragility.** Trees split on absolute values. After a regime shift the
same input lands in a different leaf, and FreqAI's reply is to *reject* rows via
`DI_threshold` and outlier filters (`do_predict = 0`) rather than adapt.

**Fat tails are averaged away.** Squared-error training treats liquidation
cascades as noise, when in crypto they are the thing worth modelling.

## LSTM in one paragraph

An LSTM reads the series one candle at a time and carries a memory cell plus a
hidden state forward. Three gates decide, at each step, what to forget from the
cell, what to write in, and what to expose. The gates are small neural nets
trained by backpropagation.

Why it exists: plain RNNs multiply gradients through many steps and they vanish,
so they cannot learn dependencies more than a few candles back. The cell's
additive update path gives gradients a highway, so memory can survive longer.

What it costs: strictly sequential, so no parallelism; slow on CPU; unstable
training; and it often collapses to a near-constant output on low signal-to-noise
data — which is exactly what happened in this repo's first backtest, where every
prediction was positive through an uptrend.

## GRU in one paragraph

A GRU is the LSTM with the bookkeeping simplified: two gates (update, reset) and
no separate cell state. It merges the hidden state and memory into one vector.

Practically: usually equal or slightly better accuracy, 20–30% fewer parameters,
faster to train, more robust on small datasets. It is the sensible default
recurrent cell.

Why it was not chosen here: it is the *same kind of model* as the LSTM. Adding it
would not teach the strategy anything new, so it would not justify a second entry
in this collection.

## TCN in one paragraph

A Temporal Convolutional Network replaces recurrence with **dilated causal
convolutions**. Each layer convolves over time with a kernel of width `k` and a
gap (dilation) between taps, and dilations double per layer: 1, 2, 4, 8, 16.

Two properties follow:

* **Receptive field grows exponentially.** With `k=3` and `L` layers the model
  sees `1 + 2(k−1)(2^L − 1)` candles (two convs per block): 61 at `L=4`, 125 at `L=5`, 253 at `L=6`.
* **Everything is parallel.** No step depends on the previous step's output, so
  the whole window trains in one shot.

"Causal" means each output position only looks leftwards. This must be
implemented by padding the **left** of the sequence, not both sides. Symmetric
padding — the default in most off-the-shelf implementations — lets future candles
influence earlier positions and silently inflates backtest results. It is the most
common bug in published TCN code.

Residual connections across each block plus LayerNorm keep deep stacks trainable
without the recurrence-induced instability of the LSTM.

## Quantile output

Instead of predicting one number, the head predicts three: the 0.1, 0.5 and 0.9
quantiles of the forward return, trained with the pinball loss

```
L_q = max(q · (y − ŷ), (q − 1) · (y − ŷ))
```

This matters more than architecture choice. It converts

```
enter_long = prediction > mean + std
```

into

```
enter_long = q10 > 0  and  (q90 − q10) < recent_median_width
```

which is a risk condition, not merely a direction condition.

Ordering is enforced structurally: the network emits `base`, then
`base − softplus(a)` and `base + softplus(b)`. Crossed quantiles are impossible,
so no post-processing sort is needed.

## Why this repo pairs LSTM and TCN

They fail in different ways, which makes them useful to compare:

| | LSTM | TCN |
|---|---|---|
| Strength | arbitrary-length memory, simple to reason about | speed, stability, long receptive field |
| Weakness | slow, unstable, prone to flat predictions | fixed window, more hyperparameters |
| Output here | point estimate | quantiles |

If a strategy works with the LSTM point estimate but not with the TCN median, the
problem is probably the signal. If the TCN's median agrees but its interval width
filters out the bad trades, that is the model earning its keep.

## Further reading

- Bai, Kolter, Koltun — *An Empirical Evaluation of Generic Convolutional and
  Recurrent Networks for Sequence Modeling* (2018)
- van den Oord et al. — *WaveNet* (2016), the first widely used dilated causal
  convolution stack
- Koenker, Hallock — *Quantile Regression* (2001), for the pinball loss
- Freqtrade — [FreqAI documentation](https://www.freqtrade.io/en/stable/freqai/)
