#!/bin/sh
# Start the agent: ./run.sh for the terminal, ./run.sh web for a browser tab.
# Another model for one run: AGENT_MODEL=kimi-k3.1-pro ./run.sh web
# Loads .env for this process only (the key never lands in your shell) and works
# inside out/ (gitignored), so files the agent writes stay out of the repo.
cd "$(dirname "$0")" || exit 1
model="$AGENT_MODEL"
set -a; . ./.env; set +a
[ -n "$model" ] && AGENT_MODEL="$model"  # a model given on the command line beats .env
mkdir -p out && cd out || exit 1
[ "$1" = web ] && exec python3 ../web.py
exec python3 ../agent_local.py
