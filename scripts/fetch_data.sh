#!/usr/bin/env bash
# Download futures candles for every pair in the whitelist.
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-user_data/configs/config_lstm.json}"
TIMEFRAME="${TIMEFRAME:-1h}"
TIMERANGE="${TIMERANGE:-20240101-}"

freqtrade download-data \
    --config "$CONFIG" \
    --timeframe "$TIMEFRAME" \
    --trading-mode futures \
    --timerange "$TIMERANGE"
