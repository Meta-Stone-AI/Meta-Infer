"""Check a candidate container against expected hashes supplied by the host."""

import hashlib
import json
from pathlib import Path
import sys


def compare(label, actual, expected):
    if actual == expected:
        return
    differences = [
        name
        for name in sorted(set(actual) | set(expected))
        if name not in actual or name not in expected or actual[name] != expected[name]
    ]
    raise ValueError(f"{label} mismatch at {differences[:6]}")


def verify_glm54(root, app, stages):
    """Verify the runtime after BuildKit copies the named context."""
    lock = json.loads((app / "models/glm54/inputs.lock").read_text())
    router = root / "bin/sgl-router"
    if (
        router.is_symlink()
        or not router.stat().st_mode & 0o111
        or hashlib.sha256(router.read_bytes()).hexdigest() != lock["bin/sgl-router"]
    ):
        raise ValueError("unexpected GLM-5.4 router")
    site = root / "site-packages"
    manifest = hashlib.sha256()
    executables = hashlib.sha256()
    count = 0
    for path in sorted(site.rglob("*"), key=lambda p: p.as_posix()):
        if path.is_symlink():
            raise ValueError(f"unexpected GLM-5.4 dependency link: {path}")
        if not path.is_file():
            continue
        name = path.relative_to(site).as_posix()
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sha.update(block)
        manifest.update(f"{sha.hexdigest()}  {name}\n".encode())
        if path.stat().st_mode & 0o111:
            executables.update(f"{name}\n".encode())
        count += 1
    compare(
        "GLM-5.4 dependencies",
        {
            "files": count,
            "links": {},
            "sha256": manifest.hexdigest(),
            "executables_sha256": executables.hexdigest(),
        },
        lock["site-packages"],
    )
    for stage, changed in stages.items():
        folder = root / stage
        compare(
            f"GLM-5.4 {stage}",
            {name: hashlib.sha256((folder / name.lstrip("/")).read_bytes()).hexdigest() for name in changed},
            changed,
        )
    print(f"Verified GLM-5.4 router, {count} dependencies and {len(stages)} private patch sets")


def verify(root, expected):
    app = root / "app"
    identity = json.loads((app / "receipt.json").read_text(encoding="utf-8"))
    compare("source inputs", identity.get("inputs", {}), expected["receipt"]["inputs"])
    compare("release receipt", identity, expected["receipt"])
    observed = {}
    for path in app.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"unexpected application link: {path}")
        if path.is_file():
            name = path.relative_to(app).as_posix()
            if name in ("receipt.json", "single-receipts.json"):
                continue
            if "__pycache__" in path.parts and path.suffix == ".pyc":
                continue
            observed[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    compare("packaged application", observed, expected["app"])
    for pattern in (
        "shared/sgl-workspace/*/.git",
        "*/opt/sglang/lib/python*/site-packages/tornado/test/test.key",
    ):
        for path in (root / "runtimes").glob(pattern):
            raise ValueError(f"unexpected runtime file: {path}")
    if "glm54" in expected:
        verify_glm54(root / "runtimes/glm54-nvfp4", app, expected["glm54"])
    for bundle, outputs in expected["outputs"].items():
        folder = root / "runtimes" / bundle
        files = json.loads((folder / "files.json").read_text(encoding="utf-8"))
        links = json.loads((folder / "links.json").read_text(encoding="utf-8"))
        compare(f"{bundle} outputs", {name: pair[1] for name, pair in files.items()}, outputs)
        compare(f"{bundle} operator links", links, expected["links"] if bundle == "pd" else {})
    compare(
        "compiled PD inputs",
        json.loads((app / "single-receipts.json").read_text()),
        expected["outputs"]["pd"],
    )
    print(
        f"Verified {identity['version']} at {identity['revision']}, "
        f"{len(observed)} application files, {len(expected['links'])} operator links"
    )


if __name__ == "__main__":
    try:
        verify(Path("/"), json.load(sys.stdin))
    except (OSError, ValueError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"image verification: {exc}")
