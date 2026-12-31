"""Apply a checked overlay/patch series or verify an already composed runtime."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def inside(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"path outside {root}: {name}")
    return path


def payload(folder, name):
    if name.startswith("shared:"):
        # Legacy installers mount the same checked files separately from each package.
        shared = Path(__file__).resolve().parents[1] / "patches/common/optimizations"
        return inside(shared if shared.is_dir() else Path("/shared-optimizations"), name[7:])
    return inside(folder, name)


def pd_series(root):
    """Merge disjoint PD targets, retaining the exact step order within each target."""
    result = {}
    for folder in ("patches/common", "models/hy4/patches", "models/glm53/patches"):
        for target, chain in json.loads((root / folder / "manifest.json").read_text()).items():
            if target in result:
                raise ValueError(f"conflicting PD target: {target}")
            for step in chain:
                inside(root / folder, step["source"])
                step["source"] = folder + "/" + step["source"]
            result[target] = chain
    return result


def prepare(root, manifest, verify=False, *, series=None):
    if series is None:
        series = json.loads(manifest.read_text())
        folder = manifest.parent
    else:
        folder = manifest
    pending = []
    for name, steps in series.items():
        if not name.startswith("/") or not steps:
            raise ValueError(f"bad patch target: {name}")
        target = inside(root, name[1:])
        current = digest(target)
        expected = steps[-1]["output_sha256"]
        sources = []
        for index, step in enumerate(steps):
            source = payload(folder, step["source"])
            if digest(source) != step["source_sha256"]:
                raise ValueError(f"source hash mismatch: {source}")
            if index and step["base_sha256"] != steps[index - 1]["output_sha256"]:
                raise ValueError(f"disconnected patch chain: {name}")
            if step["method"] not in ("overlay", "patch"):
                raise ValueError(f"unknown method for {name}")
            sources.append(source)
        if current == expected:
            continue
        # A qualified intermediate image may have applied a prefix of the series.
        starts = [i for i, s in enumerate(steps) if s["base_sha256"] == current]
        # A public overlay may only add attribution to a shipped implementation.
        # Reapply it (and any subsequent patches) to known release bytes, too.
        if steps[0]["method"] == "overlay" and current in steps[0].get("release_sha256", []):
            starts = [0]
        if verify or not starts:
            raise ValueError(f"incompatible runtime: {name} (actual SHA-256: {current})")
        start = starts[0]
        pending.append((target, list(zip(steps[start:], sources[start:]))))

    # Stage results before changing any files. A failed build never installs half a chain.
    with tempfile.TemporaryDirectory() as work:
        outputs = []
        for index, (target, changes) in enumerate(pending):
            result = Path(work) / str(index)
            if target.exists():
                shutil.copy2(target, result)
            for step, source in changes:
                if step["method"] == "overlay":
                    shutil.copyfile(source, result)
                else:
                    subprocess.run(
                        [
                            "patch",
                            "--batch",
                            "--forward",
                            "--fuzz=0",
                            str(result),
                            str(source),
                        ],
                        check=True,
                    )
                if digest(result) != step["output_sha256"]:
                    raise ValueError(f"unexpected patched content: {target}")
            outputs.append((target, result))
        for target, result in outputs:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(result, target)
            for cached in target.parent.glob(f"__pycache__/{target.stem}.*.pyc"):
                cached.unlink()
    return {"targets": len(series), "changed": len(pending)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--root", type=Path, default=Path("/"))
    args = parser.parse_args()
    print(args.manifest.name, prepare(args.root, args.manifest, args.verify))
