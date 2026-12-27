#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
root="$HOME/.cache/coding-agent-b0"
export PYTHONPATH="$root/b0/backend/src"
if [ "${RAG_VERSION:-}" = E9 ]; then
    export PYTHONPATH="$PWD/src"
fi
export PYTHONWARNINGS="ignore::SyntaxWarning"
export PYTHONDONTWRITEBYTECODE=1
export AGENT_AUDIT_LOG="$root/lite_audit.jsonl"
export TRACE_DIR="$PWD/benchmarks/results/lite/traces"
if [ "${RAG_VERSION:-}" = E9 ]; then
    export TRACE_DIR="$PWD/benchmarks/results/E9/lite/traces"
    export AGENT_AUDIT_LOG="$root/e9_lite_audit.jsonl"
fi
test -f "$PYTHONPATH/agent_system/__init__.py"
exec "$root/bootstrap/bin/uv" run --no-project --env-file .env "$root/env/bin/python" -u -m benchmarks.lite --live "$@"
