"""Prepare a verified GLM-5.4 build context without starting the upstream image."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
IMAGE_PATHS = {
    "sglang": "/sgl-workspace/sglang/python/sglang",
    "site-packages": "/opt/sglang/lib/python3.12/site-packages",
    "bin/sgl-router": "/opt/sglang/bin/sgl-router",
}
EXCLUDE = {".git", ".gitconfig", ".claude", ".env", ".netrc", "__pycache__", "direct_url.json"}


def extract_image(root: Path):
    image = (HERE / "base.lock").read_text().strip()
    if not re.fullmatch(r"lmsysorg/sglang@sha256:[a-f0-9]{64}", image):
        raise ValueError("Expected the official SGLang image pinned by digest")
    (root / "bin").mkdir(parents=True)
    container = subprocess.check_output(
        ["docker", "create", "--platform=linux/amd64", "--network=none", "--entrypoint=/bin/true", image],
        text=True,
    ).strip()
    try:
        for name, path in IMAGE_PATHS.items():
            subprocess.run(["docker", "cp", f"{container}:{path}", str(root / name)], check=True)
    finally:
        subprocess.run(["docker", "rm", "-v", container], check=True)


def copy_file(source: Path, dest: Path) -> tuple[str, bool]:
    digest = hashlib.sha256()
    # Do not follow links, copy ownership or preserve setuid bits from an offline bundle.
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    with os.fdopen(fd, "rb") as reader:
        mode = os.fstat(fd).st_mode
        if not stat.S_ISREG(mode):
            raise ValueError(f"Not a regular file: {source}")
        with dest.open("xb") as writer:
            while block := reader.read(1024 * 1024):
                digest.update(block)
                writer.write(block)
    executable = bool(mode & 0o111)
    dest.chmod(0o755 if executable else 0o644)
    return digest.hexdigest(), executable


def copy_tree(source: Path, dest: Path, expected: dict):
    # SHA-256 over sorted "sha256  relative/path\n" records. Pin executable paths
    # separately so changing e.g. a compiler's execute bit also fails verification.
    files = {}
    links = {}

    def visit(folder):
        for path in folder.iterdir():
            if path.name in EXCLUDE or path.name.endswith((".pyc", ".pyo", ".key")):
                continue
            name = path.relative_to(source).as_posix()
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                links[name] = os.readlink(path)
            elif stat.S_ISDIR(mode):
                visit(path)
            elif stat.S_ISREG(mode) and "\n" not in name:
                out = dest / name
                out.parent.mkdir(parents=True, exist_ok=True)
                files[name] = copy_file(path, out)
            else:
                raise ValueError(f"Unsupported build input: {path}")

    visit(source)
    manifest = hashlib.sha256()
    executables = hashlib.sha256()
    for name, (digest, executable) in sorted(files.items()):
        manifest.update(f"{digest}  {name}\n".encode())
        if executable:
            executables.update(f"{name}\n".encode())
    actual = {
        "files": len(files),
        "sha256": manifest.hexdigest(),
        "executables_sha256": executables.hexdigest(),
        "links": links,
    }
    if actual != expected:
        raise ValueError(
            f"{source.name} does not match inputs.lock ({len(files)} files, {manifest.hexdigest()})"
        )

    # Only recreate locked, relative links to files already verified within this tree.
    for name, target in links.items():
        link = dest / name
        link.parent.mkdir(parents=True, exist_ok=True)
        resolved = (link.parent / target).resolve()
        if Path(target).is_absolute() or not resolved.is_relative_to(dest) or not resolved.is_file():
            raise ValueError(f"Unsafe link: {name}")
        link.symlink_to(target)


def prepare(output: Path, offline: Path | None):
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise ValueError("Output must be a new or empty directory")
    output = output.resolve()
    if offline is not None and (offline.is_symlink() or output.is_relative_to(offline.resolve())):
        raise ValueError("Use a separate output outside the offline directory")
    lock = json.loads((HERE / "inputs.lock").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    # Keep unverified bytes and excluded image metadata outside the build context.
    with TemporaryDirectory(dir=output.parent) as tmp:
        if offline is None:
            offline = Path(tmp) / "image"
            extract_image(offline)
        staged = Path(tmp) / "verified"
        for path in (offline, offline / "bin", offline / "sglang", offline / "site-packages"):
            if not stat.S_ISDIR(path.lstat().st_mode):
                raise ValueError(f"Expected a directory, not a symlink: {path}")
        (staged / "bin").mkdir(parents=True)
        router = "bin/sgl-router"
        if not stat.S_ISREG((offline / router).lstat().st_mode):
            raise ValueError(f"Expected a regular file: {router}")
        if copy_file(offline / router, staged / router) != (lock[router], True):
            raise ValueError(f"{router} does not match inputs.lock or is not executable")
        for name in ("sglang", "site-packages"):
            copy_tree(offline / name, staged / name, lock[name])
        staged.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New or empty build context directory")
    args = parser.parse_args()
    offline = os.environ.get("METAINFER_GLM54_RUNTIME_DIR")
    try:
        prepare(args.output, Path(offline) if offline else None)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"GLM-5.4 runtime preparation failed: {exc}\n")
    print(f"Verified GLM-5.4 runtime in {args.output}")


if __name__ == "__main__":
    main()
