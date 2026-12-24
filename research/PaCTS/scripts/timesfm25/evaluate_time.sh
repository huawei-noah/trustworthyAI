#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
exec "${PYTHON:-python}" "$ROOT/run.py" evaluate-time "timesfm25_${CONTEXT:-8192}" --gpu "${GPU:-0}" "$@"
