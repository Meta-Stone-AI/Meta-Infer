"""Stream an allowlisted Docker context from a checkout or a Git-free source archive.

After staging new build inputs, refresh tools/build_context.txt with --write.
The index selects names only. A development build still uses working-tree bytes.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "tools/build_context.txt"
COMMON = (".dockerignore", "tools")
STAGES = {
    "base": COMMON
    + (
        "docker/Dockerfile.base",
        "base.lock",
        "VERSION",
        "LICENSE",
        "NOTICE",
        "engine",
        "kernels",
        "metainfer",
        "mi_runtime",
        "models",
        "patches",
    ),
    "step5": COMMON + ("models/step5",),
    "full": COMMON
    + ("docker/Dockerfile.full", "models/glm53_flash", "models/glm54", "patches/common/optimizations"),
}
ROOTS = sorted({name for stage in STAGES.values() for name in stage})
SPECIAL_FILES = {
    "models/glm54/base.lock",
    "models/glm54/inputs.lock",
    "models/step5/source/.gitattributes",
    # Python startup hooks in the pinned Flash tree, not checkpoints.
    "models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/b12x_shared_decode.pth",
    "models/glm53_flash/optimizations/src/glm53_flash_fp8/frozen/pcie_complete.pth",
}
EXTENSIONS = {
    ".py",
    ".sh",
    ".cu",
    ".cuh",
    ".cpp",
    ".cc",
    ".h",
    ".hpp",
    ".patch",
    ".json",
    ".sha256",
    ".txt",
    ".md",
    ".enabled",
}


def selected(name, roots):
    return any(name == prefix or name.startswith(prefix + "/") for prefix in roots)


def check_path(root, name):
    path = Path(name)
    if (
        not selected(name, ROOTS)
        or path.as_posix() != name
        or ".." in path.parts
        or any(c in name for c in "\r\n\0\\")
        or not name.isprintable()
    ):
        raise ValueError(f"invalid build path: {name!r}")
    if name not in ROOTS and name not in SPECIAL_FILES:
        if any(part.startswith(".") or part == "__pycache__" for part in path.parts):
            raise ValueError(f"hidden build input: {name}")
        if path.suffix not in EXTENSIONS and path.name not in {
            "Dockerfile",
            "LICENSE-BSD-3-Clause",
            "arm",
            "enabled",
        }:
            raise ValueError(f"unsupported build input: {name}")
    source = root / path
    if source.resolve() != source or not source.is_file():
        raise ValueError(f"build input missing, linked or not a regular file: {name}")


def tracked(root):
    if not (root / ".git").exists():
        raise ValueError("--write requires a Git checkout")
    data = subprocess.check_output(["git", "ls-files", "-z", "--", *ROOTS], cwd=root)
    return sorted(set(data.decode("utf-8").split("\0")) - {""})


def inputs(root, *, write=False):
    manifest = root / MANIFEST
    if manifest.is_symlink() or manifest.parent.is_symlink():
        raise ValueError("build manifest must be a regular file")
    indexed = tracked(root) if write or (root / ".git").exists() else None
    # Each package owns its allowlist. A source archive can be built without Git.
    if write:
        names = indexed
    else:
        names = manifest.read_text(encoding="utf-8").splitlines()
        if names != sorted(set(names)):
            raise ValueError("build manifest must be sorted and unique")
        for index in sorted((root / "models").glob("*/build_inputs.txt")):
            if indexed is not None and index.relative_to(root).as_posix() not in indexed:
                continue
            check_path(root, index.relative_to(root).as_posix())
            entries = index.read_text(encoding="utf-8").splitlines()
            if entries != sorted(set(entries)) or "build_inputs.txt" not in entries:
                raise ValueError(f"invalid package manifest: {index}")
            for entry in entries:
                if Path(entry).is_absolute() or Path(entry).as_posix() != entry or ".." in Path(entry).parts:
                    raise ValueError(f"invalid package input: {entry}")
                names.append((index.parent / entry).relative_to(root).as_posix())
        names.sort()
        if len(names) != len(set(names)):
            raise ValueError("duplicate build input")
        if indexed is not None and names != indexed:
            changed = sorted(set(names) ^ set(indexed))
            raise ValueError(
                f"build inputs changed: {changed[:5]}. "
                "Stage intended paths and run python3 tools/build_context.py --write"
            )
    if MANIFEST not in names or "VERSION" not in names:
        raise ValueError("stage tools/build_context.txt and VERSION before refreshing the manifest")
    for name in names:
        check_path(root, name)
    if write:
        common = []
        packages = {}
        for name in names:
            parts = name.split("/")
            if len(parts) > 2 and parts[0] == "models" and f"models/{parts[1]}/__init__.py" in names:
                packages.setdefault(parts[1], set()).add("/".join(parts[2:]))
            else:
                common.append(name)
        for key, entries in packages.items():
            path = root / "models" / key / "build_inputs.txt"
            if path.is_symlink():
                raise ValueError(f"linked package index: {path}")
            entries.add(path.name)
            path.write_text("".join(n + "\n" for n in sorted(entries)), encoding="utf-8")
        manifest.write_text("".join(name + "\n" for name in common), encoding="utf-8")
    return names


def profile_stage(name):
    return {"glm54": "full", "glm53_flash": "full", "step5": "step5"}.get(Path(name).parts[1], "base")


def archive(root, stage, work, stream):
    work = work.resolve()
    names = inputs(root)
    paths = []
    profiles = set()
    for name in names:
        if not selected(name, STAGES[stage]):
            continue
        target = name
        if Path(name).match("models/*/profiles/*.json"):
            if profile_stage(name) != stage:
                continue
            target = "profiles/" + Path(name).name
            if target in profiles:
                raise ValueError(f"duplicate deployment profile: {target}")
            profiles.add(target)
        paths.append((root / name, target))
    # Extra inputs come only from the checked cache or a fresh, private build directory.
    if stage == "base":
        # Offline caches may link the pinned tarball. The build script and the
        # Dockerfile both check its digest, independently of this source list.
        paths += [
            ((root / "hpc.tar.gz").resolve(strict=True), "hpc.tar.gz"),
            (work / ".release/receipt.json", ".release/receipt.json"),
        ]
    elif stage == "step5":
        if not __package__:
            sys.path.insert(0, str(ROOT))
        from models.step5.build import preview_inputs

        paths.extend(preview_inputs(root, work, set(names)))
    with tarfile.open(fileobj=stream, mode="w|", bufsize=1024 * 1024, dereference=True) as tar:
        for source, name in paths:
            if source.resolve() != source or not source.is_file():
                raise ValueError(f"expected a regular file: {name}")
            with source.open("rb") as file:
                entry = tar.gettarinfo(fileobj=file, arcname=name)
                # Fractional mtimes add a leading PAX header. Buildx peeks at
                # the first block to distinguish a tar stream from a Dockerfile.
                entry.mtime = 0
                entry.uid = entry.gid = 0
                entry.uname = entry.gname = ""
                tar.addfile(entry, file)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--write", action="store_true")
    actions.add_argument("--check", action="store_true")
    actions.add_argument("--stage", choices=STAGES)
    actions.add_argument("--identity", type=Path, help="print receipt revision and version")
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.identity:
        data = json.loads(args.identity.read_text())
        fields = (data["revision"], data["version"])
        if not all(
            isinstance(f, str) and f and f.isprintable() and not any(c.isspace() for c in f) for f in fields
        ):
            raise ValueError("invalid build identity")
        print(*fields)
    elif args.stage:
        if not args.work:
            parser.error("--stage requires --work")
        archive(ROOT, args.stage, args.work, sys.stdout.buffer)
    else:
        names = inputs(ROOT, write=args.write)
        print(f"Build inputs: {len(names)} files")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f"build context: {exc}")
