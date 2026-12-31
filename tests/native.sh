#!/usr/bin/env bash
# Compare both installed packages, including files outside the patch inventory.
set -euo pipefail
cd "$(dirname "$0")/.."
base=$(cat base.lock)
image=${IMAGE:-metainfer:single-p1}
temp=$(mktemp -d)
trap 'rm -rf "$temp"' EXIT

snapshot() {
    docker run --rm -i --network none --entrypoint /usr/bin/python3 "$1" -B - "$2" <<'PY'
import hashlib
from pathlib import Path
import sys

if sys.argv[1] == "native":
    from metainfer.__main__ import activate
    activate("native")
    assert not {"mi_runtime", "sglang", "torch"}.intersection(sys.modules)
for package in ("/sgl-workspace/sglang/python/sglang",
                "/opt/sglang/lib/python3.12/site-packages/flashinfer"):
    root = Path(package)
    if not (root / "__init__.py").exists():
        raise SystemExit(f"package missing: {package}")
    for p in sorted(root.rglob("*")):
        if "__pycache__" in p.parts or p.suffix == ".pyc":
            continue
        if p.is_symlink():
            print(p, "->", p.readlink())
        elif p.is_file():
            h = hashlib.sha256()
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    h.update(block)
            print(p, h.hexdigest())
PY
}
snapshot "$base" base >"$temp/base"
snapshot "$image" native >"$temp/native"
diff -u "$temp/base" "$temp/native"
echo "PASS: $(wc -l <"$temp/base") package files and links match the pinned upstream"
