#!/usr/bin/env bash
# Build the archive, then run its unit tests and doctests without checkout-only inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
cargo package --locked "$@"
version=$(cargo pkgid -p gridflow)
version=${version##*#}
version=${version##*@}
cargo test --locked --manifest-path "${CARGO_TARGET_DIR:-target}/package/gridflow-$version/Cargo.toml"
