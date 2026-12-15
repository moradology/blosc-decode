#!/usr/bin/env bash
# Differential oracle: fresh frames from pinned c-blosc (python-blosc bundles c-blosc 1.21.7)
# and liblz4 are decoded by blosc-decode and compared byte-for-byte.
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=$(mktemp -d)
trap 'rm -rf "$dir"' EXIT
uv run --no-project --with blosc==1.11.3 --with lz4==4.4.4 python -I tests/oracle/generate.py "$dir"
export BLOSC_ORACLE_DIR="$dir"
cargo test --test oracle -- --nocapture "$@"
cargo test --test oracle --features simd -- --nocapture "$@"
