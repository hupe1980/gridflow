#!/usr/bin/env bash
# The default build stays free of the CGMES reader's dependencies. Then build the archive and
# run its unit tests and doctests, default features, without checkout-only inputs.
set -euo pipefail
cd "$(dirname "$0")/.."
tree=$(cargo tree --locked -p gridflow -e normal --prefix none)
if extra=$(grep -E '^(cim-kit|quick-xml) ' <<<"$tree"); then
    echo "the default build depends on ${extra//$'\n'/, }: keep it behind the feature cim"
    exit 1
fi
cargo package --locked "$@"
version=$(cargo pkgid -p gridflow)
version=${version##*#}
version=${version##*@}
cargo test --locked --manifest-path "${CARGO_TARGET_DIR:-target}/package/gridflow-$version/Cargo.toml"
