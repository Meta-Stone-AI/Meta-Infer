"""Build the DeepSeek variant from the pinned, unmodified SGLang installation."""

import json
import os
from pathlib import Path

if __package__:
    from .prepare import digest, inside, prepare
else:
    from prepare import digest, inside, prepare


COMMIT = "168f85b3a1d85935da845cef2dd7fdd777329db1"
PACKAGE = "sgl-workspace/sglang/python/sglang"


def install(root, manifest, commit):
    if commit != COMMIT:
        raise ValueError(f"DeepSeek requires SGLang {COMMIT}")
    targets = json.loads(manifest.read_text())
    for path in targets:
        if not path.startswith((f"/{PACKAGE}/srt/", f"/{PACKAGE}/kernels/")) or ".." in Path(path).parts:
            raise ValueError(f"unexpected DeepSeek target {path}")
    print(prepare(root, manifest))
    prepare(root, manifest, verify=True)
    receipts = {}
    for name in targets:
        target = inside(root, name[1:])
        compile(target.read_text(), name, "exec")
        receipts[name] = digest(target)
    receipt = root / "app/deepseek-receipts.json"
    receipt.parent.mkdir(exist_ok=True)
    receipt.write_text(json.dumps(receipts, indent=2, sort_keys=True))
    return receipts


if __name__ == "__main__":
    install(Path("/"), Path("/patches/manifest.json"), os.environ.get("SGLANG_BUILD_COMMIT"))
