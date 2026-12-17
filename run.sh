#!/usr/bin/env bash
# One command to see the PaXini tactile board in a browser.
#   ./run.sh              live data from /dev/ttyACM1
#   ./run.sh --demo       synthetic data (no hardware needed)
#   ./run.sh --port 8899  pick the HTTP port
set -euo pipefail
cd "$(dirname "$0")"
exec python3 serve.py "$@"
