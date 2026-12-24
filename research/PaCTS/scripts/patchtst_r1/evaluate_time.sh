#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON:-python}" "$ROOT/run.py" evaluate-time "patchtst_r1_${CONTEXT:-8064}" --gpu "${GPU:-0}" "$@"
