#!/usr/bin/env bash
# Run a FreqAI backtest.
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-user_data/configs/config_lstm.json}"
STRATEGY="${STRATEGY:-FreqAIStrategy}"
FREQAIMODEL="${FREQAIMODEL:-LSTMRegressor}"
TIMERANGE="${TIMERANGE:-20250601-20251001}"

freqtrade backtesting \
    --config "$CONFIG" \
    --strategy "$STRATEGY" \
    --freqaimodel "$FREQAIMODEL" \
    --timerange "$TIMERANGE"
