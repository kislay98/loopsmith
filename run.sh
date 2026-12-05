#!/bin/sh
# Start the agent: loads .env for this process only (the key never lands in your shell)
# and works inside out/ (gitignored), so files the agent writes stay out of the repo.
cd "$(dirname "$0")" || exit 1
set -a; . ./.env; set +a
mkdir -p out && cd out || exit 1
exec python3 ../agent_local.py
