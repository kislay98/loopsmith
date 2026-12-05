#!/bin/sh
# Start the agent: ./run.sh for the terminal, ./run.sh web for a browser tab.
# Loads .env for this process only (the key never lands in your shell) and works
# inside out/ (gitignored), so files the agent writes stay out of the repo.
cd "$(dirname "$0")" || exit 1
set -a; . ./.env; set +a
mkdir -p out && cd out || exit 1
[ "$1" = web ] && exec python3 ../web.py
exec python3 ../agent_local.py
