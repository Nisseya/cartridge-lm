#!/usr/bin/env bash
# Lightweight userspace C compiler wrapper for Triton / torch.compile via ziglang.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ZIG_GLOBAL_CACHE_DIR="${ZIG_GLOBAL_CACHE_DIR:-/tmp/zig_cache}"
export ZIG_LOCAL_CACHE_DIR="${ZIG_LOCAL_CACHE_DIR:-/tmp/zig_cache}"
exec "${SCRIPT_DIR}/../.venv/bin/python" -m ziglang cc "$@"
