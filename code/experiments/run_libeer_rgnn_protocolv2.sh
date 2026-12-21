#!/usr/bin/env bash
# Compatibility entry. Use the common source-only protocol, never the old patched trainer.
set -euo pipefail
cd "$(dirname "$0")/../.."
exec "${PYTHON:-python}" scripts/run_controls.py libeer --variants RGNN \
  --seeds "${SEED:-2024}" --sessions "${SESSIONS:-1}" --execute "$@"
