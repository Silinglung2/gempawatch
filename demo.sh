#!/usr/bin/env bash
# Terminal demo for the DEV post. No face, no voice: record this window,
# then cut to the Sentry trace it produced (conversation gempawatch-v2-q1-latest).
#
#   export SENTRY_DSN="..."   # from the gempawatch project's Client Keys
#   ./demo.sh
#
# Takes about two minutes on CPU. A recorded run from 19 December 2026 is in
# results/sentry-demo-live.log if you would rather show the output than wait.
set -euo pipefail
cd "$(dirname "$0")"
: "${SENTRY_DSN:?set SENTRY_DSN first (Client Keys in the Sentry project)}"
.venv/bin/python -u -m gempawatch.eval --live --question q1 \
  --out results/sentry-demo-live.json
echo
echo "Now open Sentry -> project gempawatch -> AI Agents / Conversations"
echo "and show conversation gempawatch-v2-q1-latest:"
echo "invoke_agent -> chat -> execute_tool latest_quake -> chat."
