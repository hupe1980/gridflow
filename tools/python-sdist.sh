#!/usr/bin/env bash
# Install the exact source archive to be uploaded, with only runtime dependencies.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
if [[ $# == 0 ]]; then
    uv build "$root/python" --sdist --out-dir "$tmp"
    set -- "$tmp"/*.tar.gz
fi
[[ $# == 1 && -f "$1" ]] || { echo "expected one source archive" >&2; exit 1; }
uv venv --python 3.11 "$tmp/venv"
uv pip install --python "$tmp/venv/bin/python" "$1"
cd "$tmp"
venv/bin/python -I - "$root" <<'PY'
import importlib.metadata as md
from pathlib import Path
import re
import sys
import tomllib

import gridflow

root = Path(sys.argv[1])
assert Path(gridflow.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
version = tomllib.loads((root / "Cargo.toml").read_text())["workspace"]["package"]["version"]
assert gridflow.__version__ == md.version("gridflow") == version
readme = (root / "python/README.md").read_text(encoding="utf-8")
assert readme.strip() in md.metadata("gridflow").get_payload()
for path in [root / "README.md", root / "python/README.md", root / "site/content/_index.md"]:
    blocks = re.findall(r"```python\n(.*?)```", path.read_text(encoding="utf-8"), re.S)
    assert blocks, path
    for block in blocks:
        exec(compile(block, str(path), "exec"), {})
assert round(gridflow.example().solve().u_pu(3), 4) == 0.9551
PY
for name in feeder measured substation; do
    venv/bin/gridflow example "$name" > "$name.json"
    cmp "$name.json" "$root/examples/$name.json"
    venv/bin/gridflow solve "$name.json" > /dev/null
done
