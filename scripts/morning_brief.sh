#!/usr/bin/env bash
# Morning routine: optional Robinhood refresh, then launch the dashboard.
#
# Usage:
#   ./scripts/morning_brief.sh          # ask whether to pull Robinhood
#   ./scripts/morning_brief.sh --pull   # always pull Robinhood first
#   ./scripts/morning_brief.sh --no-pull # skip pull, go straight to dashboard
#
# Pre-reqs:
#   - .env in the project root with FINNHUB_API_KEY
#   - conda env (or venv) already activated, or this script is run with
#     the right interpreter on PATH

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Load .env into the current shell so streamlit / scripts can see it.
if [[ -f .env ]]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

mode="${1:-ask}"

case "$mode" in
    --pull)
        echo ">> Pulling fresh Robinhood portfolio..."
        python scripts/pull_robinhood.py
        ;;
    --no-pull)
        echo ">> Skipping Robinhood pull, using cached robinhood_snapshot.json."
        ;;
    ask|"")
        echo "Did you trade since the last pull? [y/N]"
        read -r answer
        if [[ "$answer" =~ ^[Yy]$ ]]; then
            echo ">> Pulling fresh Robinhood portfolio..."
            python scripts/pull_robinhood.py
        else
            echo ">> Skipping Robinhood pull."
        fi
        ;;
    *)
        echo "Unknown flag: $mode"
        echo "Usage: $0 [--pull|--no-pull]"
        exit 1
        ;;
esac

if [[ ! -f data/robinhood_snapshot.json ]]; then
    echo "ERROR: data/robinhood_snapshot.json not found."
    echo "Run: python scripts/pull_robinhood.py"
    exit 1
fi

echo ">> Last snapshot:"
ls -l data/robinhood_snapshot.json | awk '{print "   " $6, $7, $8}'
echo

echo ">> Launching dashboard at http://localhost:8501 (Ctrl-C to stop)"
exec streamlit run app/daily_brief_app.py
