"""Reconstruct the pinned Step5 package before installing its isolated overlay."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

PACKAGE = "sgl-workspace/sglang/python/sglang/"
MAP = "opt/meta-infer/step5-frontier/expert-location.json"
PROFILE = Path(__file__).resolve().parent
SOURCE = PROFILE / "source"


def preview_inputs(root, work, names):
    """Mirror restore's preview selection. Omit unrelated upstream files."""
    preview = work / "step5-upstream/python/sglang"
    package = "sgl-workspace/sglang/python/sglang/"
    files = json.loads((root / "models/step5/files.json").read_text())
    patches = json.loads((root / "models/step5/source/patches.json").read_text())
    for target in sorted(files):
        if not target.startswith(package) or target.endswith(".so.cuda"):
            continue
        relative = target.removeprefix(package)
        if relative in patches:
            if patches[relative]["base"] != "preview":
                continue
        elif "models/step5/source/python/" + relative in names:
            continue
        # A symlink to another file inside the checked preview becomes a regular
        # file at the requested path. Never follow a link outside the preview.
        source = preview / relative
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError(f"invalid Step5 input: {relative}")
        resolved = source.resolve(strict=True)
        if not resolved.is_relative_to(preview):
            raise ValueError(f"external Step5 input: {relative}")
        yield resolved, source.relative_to(work).as_posix()


def checked(directory, relative, expected):
    path = directory / relative
    if not path.resolve().is_relative_to(directory.resolve()) or not path.is_file():
        raise ValueError(f"missing or external Step5 input: {relative}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"unexpected SHA-256: {relative}")
    return path


def restore(files, patches, source, inputs, bases, stage, libraries=None):
    """Reconstruct and hash every target in a temporary tree before installation."""
    patches = dict(patches)
    for key, expected in files.items():
        if key != MAP and not key.startswith(PACKAGE) and key != "app/models/step5/warm_selection.py":
            raise ValueError(f"unexpected Step5 target {key}")
        if ".." in Path(key).parts:
            raise ValueError(f"unsafe target {key}")
        name = key.removeprefix(PACKAGE)
        # Preview files may add model support but must never silently replace
        # a file provided by the pinned SGLang base or shared runtime.
        if key.startswith(PACKAGE) and (
            patches.get(name, {}).get("base") == "preview"
            or (name not in patches and not (source / "python" / name).is_file() and name.endswith(".py"))
        ):
            for layer in ("upstream", "pd"):
                if layer in bases and (bases[layer] / name).exists():
                    raise ValueError(f"Step5 preview shadows {layer} file: {name}")
        dest = stage / key
        dest.parent.mkdir(parents=True, exist_ok=True)
        if key == MAP:
            src = checked(source, "expert-location.json", expected)
        elif key.endswith(".so.cuda"):
            if libraries is None:
                continue
            src = checked(libraries, name, expected)
        elif name in patches:
            entry = patches.pop(name)
            base = checked(bases[entry["base"]], name, entry["before"])
            patch = checked(source / "patches", name + ".patch", entry["patch"])
            shutil.copyfile(base, dest)
            subprocess.run(["patch", "-s", "-f", "-F", "0", str(dest), str(patch)], check=True)
            src = None
        elif (source / "python" / name).is_file():
            src = checked(source / "python", name, expected)
        else:
            src = checked(inputs, name, expected)
        if src is not None:
            shutil.copyfile(src, dest)
        checked(stage, key, expected)
        if key.endswith(".py"):
            compile(dest.read_bytes(), name, "exec")
    if patches:
        raise ValueError("unexpected entries in Step5 patch manifest")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "install"])
    parser.add_argument("--inputs", type=Path, required=True, help="pinned preview checkout root")
    parser.add_argument("--upstream", type=Path, default=Path("/") / PACKAGE)
    parser.add_argument("--pd", type=Path, default=Path("/runtimes/pd/files") / PACKAGE)
    parser.add_argument("--libraries", type=Path, help="compiled library directory")
    args = parser.parse_args()
    files = json.loads((PROFILE / "files.json").read_text())
    patches = json.loads((SOURCE / "patches.json").read_text())
    if args.action == "install" and not args.libraries:
        parser.error("install requires --libraries")
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        preview = args.inputs / "python/sglang"
        bases = {"upstream": args.upstream, "pd": args.pd, "preview": preview}
        restore(files, patches, SOURCE, preview, bases, stage, args.libraries)
        print(
            "verified",
            len(list(stage.rglob("*.py"))),
            "Python files, expert map and",
            len(list(stage.rglob("*.so.cuda"))),
            "native libraries",
        )
        if args.action == "install":
            from models.step5.bundle import bundle

            if not Path("/runtimes/pd/files.json").is_file():
                raise ValueError("build the unified runtime first")
            bundle(files, stage, Path("/"))


if __name__ == "__main__":
    main()
