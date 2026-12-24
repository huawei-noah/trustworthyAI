#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON:-python}" "$ROOT/run.py" evaluate-time "chronos2_${CONTEXT:-4096}" --gpu "${GPU:-0}" "$@"
