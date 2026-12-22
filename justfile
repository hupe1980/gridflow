# CI sets this for every job. A local gate that does not deny warnings cannot
# reproduce a CI failure.
export RUSTFLAGS := "-D warnings"

default: ci

# Everything CI gates on, runnable locally (site aside).
ci: test lint wasm deny

# Check the tools the recipes need.
doctor:
    #!/usr/bin/env bash
    set -uo pipefail
    for tool in cargo rustup just zola cargo-deny uv node; do
        if command -v "$tool" >/dev/null; then echo "ok       $tool"; else echo "missing  $tool"; fi
    done
    rustup toolchain list | grep -q '^1.88.0' && echo "ok       rust 1.88.0 (MSRV)" || echo "missing  rustup toolchain install 1.88.0"
    rustup toolchain list | grep -q '^nightly' && echo "ok       nightly (docs)" || echo "missing  rustup toolchain install nightly"
    rustup target list --installed | grep -q '^wasm32-wasip1' && echo "ok       wasm32-wasip1" || echo "missing  rustup target add wasm32-wasip1 wasm32-unknown-unknown"

test:
    cargo test --locked --all-features
    cargo +1.88.0 test --locked --all-features

lint:
    cargo fmt --all -- --check
    cargo clippy --locked --all-targets --all-features -- -D warnings
    # As docs.rs builds it: nightly, every feature, `--cfg docsrs`.
    RUSTDOCFLAGS="-D warnings --cfg docsrs" cargo +nightly doc --locked --all-features --no-deps
    # The crate as published builds on its own with its default features (dirty: a local tree
    # has uncommitted work).
    tools/check-crate.sh --allow-dirty

fmt:
    cargo fmt --all

# The crate builds for the browser (wasm32, single-threaded) and computes there the bits it
# computes natively (tests/portable.rs under Node's WASI).
wasm:
    cargo build --locked --lib --target wasm32-unknown-unknown
    CARGO_TARGET_WASM32_WASIP1_RUNNER="node --no-warnings tools/wasi.mjs" cargo test --locked --target wasm32-wasip1 --test portable

# Regenerate the oracle data in tests/data (Power Grid Model, OpenDSS, pandapower) and the
# recorded SoCal feeder (a 350 MB download). Check pandapower's bundled networks and SimBench
# against pandapower, MATPOWER cases against MATPOWER's equations, and CGMES conformity models
# against their published results when CGMES_CONFORMITY names them (needs uv).
oracle:
    uv sync -q --project oracle --reinstall-package gridflow
    uv run --project oracle python oracle/generate.py
    uv run --project oracle python oracle/four_wire.py
    uv run --project oracle python oracle/controls.py
    uv run --project oracle python oracle/phase_shift.py
    uv run --project oracle python oracle/estimation.py
    uv run --project oracle python oracle/taps.py
    cd oracle && uv run python -m unittest -q test_socal
    uv run --project oracle python oracle/socal.py
    uv run --project oracle python oracle/short_circuit.py
    uv run --project oracle python oracle/hosting.py
    uv run --project oracle python oracle/sensitivity.py
    uv run --project oracle python oracle/simulation.py
    uv run --project oracle python oracle/contingency.py
    uv run --project oracle python oracle/envelopes.py
    uv run --project oracle python oracle/pandapower_nets.py
    uv run --project oracle python oracle/pandapower_check.py
    uv run --project oracle python oracle/matpower_check.py
    uv run --project oracle python oracle/cgmes_check.py

# Compare consumed outputs. Only --publish replaces the study in site/data/bench.json.
bench *args:
    uv sync -q --project oracle --reinstall-package gridflow
    uv run --project oracle python oracle/bench.py --study {{args}}

# Licences, advisories, sources (deny.toml).
deny:
    cargo deny --all-features check

# The Python package: clippy, build, ruff, mypy, stubtest, pytest (needs uv).
python:
    tools/python-check.sh

# The documentation site (site/).
site:
    zola --root site build

# Build the Python source distribution and exercise the installed package in isolation.
sdist:
    tools/python-sdist.sh
