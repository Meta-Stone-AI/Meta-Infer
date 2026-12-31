"""Compose the official installation in place, never create another sglang tree."""

from pathlib import Path
import json
from prepare import prepare, inside, digest, pd_series
from check_dispatch import check_dispatch

sg = Path("/sgl-workspace/sglang/python/sglang")
fi = Path("/opt/sglang/lib/python3.12/site-packages/flashinfer")
operators = Path("/app/metainfer_kernels")
source = Path("/inputs/patches")
series = pd_series(source.parent)
for path in series:
    if (
        not (
            Path(path).is_relative_to(sg)
            or Path(path).is_relative_to(fi)
            or path
            in ("/opt/meta-infer/controls/hy4/fused_prefill_indexer.enabled", "/hy4-align/control/arm")
        )
        or ".." in Path(path).parts
    ):
        raise ValueError(path)
print(prepare(Path("/"), source.parent, series=series))
print(prepare(Path("/"), source.parent, series=series, verify=True))
receipts = {p: v[-1]["output_sha256"] for p, v in series.items()}
for name, implementation in json.loads((source / "operators.json").read_text()).items():
    target = inside(sg, name)
    kernel = inside(operators, implementation)
    if not kernel.is_file() or target.exists():
        raise ValueError(name)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(kernel)
    receipts[str(target)] = digest(kernel)
for filename in receipts:
    if filename.endswith(".py"):
        source_text = Path(filename).read_text()
        compile(source_text, filename, "exec")
        check_dispatch(source_text, filename)
Path("/app/single-receipts.json").write_text(json.dumps(receipts, sort_keys=True, indent=2))
