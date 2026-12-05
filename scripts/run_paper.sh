#!/usr/bin/env bash
# Launch paper trading (dry-run) against live market data.
#
#   bash scripts/run_paper.sh              # default config
#   CONFIG=user_data/configs/config_paper.json bash scripts/run_paper.sh
#
# Runs in the foreground; use tmux or screen to detach.
set -euo pipefail

cd "$(dirname "$0")/.."

CONFIG="${CONFIG:-user_data/configs/config_paper.json}"
STRATEGY="${STRATEGY:-HorizonStrategy}"
FREQAIMODEL="${FREQAIMODEL:-TCNRegressor}"
LOG="${LOG:-user_data/logs/paper.log}"

mkdir -p "$(dirname "$LOG")"

if [ ! -f ".venv/bin/activate" ]; then
    echo "error: .venv not found. Run scripts/setup.sh first." >&2
    exit 1
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "preflight..."
python scripts/preflight.py "$CONFIG"

echo
echo "starting paper trading"
echo "  config:  $CONFIG"
echo "  strategy: $STRATEGY"
echo "  model:    $FREQAIMODEL"
echo "  log:      $LOG"
echo

exec freqtrade trade \
    --config "$CONFIG" \
    --strategy "$STRATEGY" \
    --freqaimodel "$FREQAIMODEL" \
    2>&1 | tee -a "$LOG"
