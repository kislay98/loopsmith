#!/bin/sh
# Start the agent: ./run.sh for the terminal, ./run.sh web for a browser tab.
# Another model for one run: AGENT_MODEL=kimi-k3.1-pro ./run.sh web
# Another working folder:    AGENT_DIR=~/code/my-scratch ./run.sh web
# Loads .env for this process only (the key never lands in your shell). The agent works
# in AGENT_DIR, or in out/ (gitignored) by default, and can only write files inside it.
if [ -n "$AGENT_DIR" ]; then
  # Resolve now, before the cd below, so a path relative to where you are still works.
  dir=$(cd "$AGENT_DIR" 2>/dev/null && pwd -P) || { echo "AGENT_DIR not found: $AGENT_DIR" >&2; exit 1; }
  case "$dir/" in
    "$HOME/Documents/GitHub/"*) echo "Refusing $dir: company repos stay away from cloud models." >&2; exit 1 ;;
  esac
fi
cd "$(dirname "$0")" || exit 1
repo=$(pwd -P)
model="$AGENT_MODEL"
set -a; . ./.env; set +a
[ -n "$model" ] && AGENT_MODEL="$model"  # a model given on the command line beats .env
[ -z "$dir" ] && mkdir -p out && dir="$repo/out"
cd "$dir" || exit 1
[ "$1" = web ] && exec python3 "$repo/web.py"
exec python3 "$repo/agent_local.py"
