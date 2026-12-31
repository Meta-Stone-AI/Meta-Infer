"""Validate and package one committed Meta-Infer revision. Never tag Git or upload artifacts."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

if __package__:
    from .release_receipt import receipt
else:
    from release_receipt import receipt

ROOT = Path(__file__).resolve().parents[1]


def output(*command, cwd=ROOT):
    return subprocess.check_output(command, cwd=cwd, text=True).strip()


def source_revision(root):
    if not (root / ".git").exists():
        raise ValueError("Release packaging needs a Git checkout. For a source archive run make image.")
    if output("git", "status", "--porcelain", "--untracked-files=normal", cwd=root):
        raise ValueError("Release requires a clean checkout. Review git status first.")
    return output("git", "rev-parse", "HEAD", cwd=root)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def checksums(folder):
    rows = []
    for file in sorted(folder.iterdir()):
        if file.name == "SHA256SUMS":
            continue
        if file.is_symlink() or not file.is_file():
            raise ValueError(f"Unexpected release output {file.name}")
        with file.open("rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        rows.append(f"{h.hexdigest()}  {file.name}\n")
    (folder / "SHA256SUMS").write_text("".join(rows), encoding="ascii")


def extract(archive, work):
    with tarfile.open(archive) as tar:
        for entry in tar:
            path = Path(entry.name)
            if path.is_absolute() or ".." in path.parts or not (entry.isfile() or entry.isdir()):
                raise ValueError(f"Unsupported source archive member {entry.name}")
            if entry.isdir():
                (work / path).mkdir(parents=True, exist_ok=True)
                continue
            target = work / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(entry) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            target.chmod(entry.mode & 0o755)


def install_outputs(stage, destination, identity):
    # Do not replace someone else's existing directory, additional files or links.
    if destination.is_symlink():
        raise ValueError(f"Refusing a symlink destination: {destination}")
    if not destination.exists():
        stage.rename(destination)
        return
    previous = destination / "receipt.json"
    if not previous.is_file() or previous.is_symlink() or json.loads(previous.read_text()) != identity:
        raise ValueError(f"Destination does not match this release: {destination}")
    expected = {f.name for f in stage.iterdir()}
    if any(f.name not in expected or f.is_symlink() or not f.is_file() for f in destination.iterdir()):
        raise ValueError("Existing output has extra files. Preserve it and select another --output-dir.")
    backup = stage.parent / "previous"
    destination.rename(backup)
    try:
        stage.rename(destination)
    except BaseException:
        backup.rename(destination)
        raise


def make(source, target, env, log):
    print(f"Running {target} in the exported tree", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        proc = subprocess.Popen(
            ["make", target],
            cwd=source,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            env=env,
        )
        with proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
        if proc.returncode:
            raise subprocess.CalledProcessError(proc.returncode, proc.args)


def build_records(metadata, images, revision):
    stages = {}
    for name, tag in images.items():
        data = json.loads((metadata / f"{name}.json").read_text(encoding="utf-8"))
        identity = output("docker", "image", "inspect", "--format", "{{.Id}}", tag)
        if not re.fullmatch(r"sha256:[a-f0-9]{64}", identity) or identity != data.get(
            "containerimage.digest"
        ):
            raise ValueError(
                f"{name} Buildx digest does not match its local image. Use the containerd image store."
            )
        record = data.get("buildx.build.provenance")
        if not isinstance(record, dict) or not record.get("buildType"):
            raise ValueError(f"Missing Buildx provenance for {name}")
        if (
            name == "full"
            and data.get("containerimage.descriptor", {}).get("mediaType")
            != "application/vnd.oci.image.index.v1+json"
        ):
            raise ValueError("Use a Buildx and containerd image store that retain OCI attestations")
        stages[name] = {"image_id": identity, "provenance": record}
    return {"revision": revision, "stages": stages}


def release(args):
    commit = source_revision(ROOT)
    expected = receipt(ROOT, "all")
    if expected["revision"] != commit:
        raise ValueError("Source identity changed during release preparation")
    version = expected["version"]
    name = f"Meta-Infer-{version}"
    tag = f"rc-{commit[:12]}"
    parent = args.output_dir.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    destination = parent / f"{version}-{commit[:12]}"
    env = dict(os.environ, PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1")
    for key in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL", "MAKEOVERRIDES", "GIT_DIR", "GIT_WORK_TREE"):
        env.pop(key, None)
    for key in (
        "METAINFER_GLM54_SOURCE_DIR",
        "METAINFER_GLM54_RUNTIME_DIR",
        "METAINFER_DSV41_SOURCE_DIR",
        "METAINFER_FLASHINFER_SOURCE_DIR",
        "METAINFER_FLASH_FP8_SOURCE_DIR",
        "METAINFER_FLASH_NVFP4_SOURCE_DIR",
        "METAINFER_STEP5_PREVIEW_SOURCE_DIR",
        "METAINFER_STEP5_ARCHIVE",
    ):
        if env.get(key):
            env[key] = str(Path(env[key]).resolve())
    with tempfile.TemporaryDirectory(prefix=".build-", dir=parent) as temp:
        work = Path(temp)
        stage = work / "artifacts"
        stage.mkdir()
        archive = stage / f"{name}.tar.gz"
        subprocess.run(
            ["git", "archive", "--format=tar.gz", f"--prefix={name}/", "-o", archive, commit],
            cwd=ROOT,
            check=True,
        )
        extract(archive, work)
        source = work / name
        if receipt(source, "all") != expected:
            raise ValueError("The exported files or commit differ from the checkout")
        write_json(stage / "receipt.json", expected)
        make(source, "replay", env, work / "replay.log")
        make(source, "docs-check", env, work / "docs.log")
        if not args.source_only:
            image = args.image or f"metainfer:{tag}"
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./_:-]*:[a-zA-Z0-9_][a-zA-Z0-9_.-]*", image):
                raise ValueError("Choose an explicit tagged image name")
            if image in ("metainfer:all", "metainfer:latest"):
                raise ValueError("Use a dedicated release tag, not a deployment tag")
            env.update(IMAGE=image, SINGLE=f"metainfer:{tag}-base", WITH_STEP5=f"metainfer:{tag}-step5")
            if len({env["IMAGE"], env["SINGLE"], env["WITH_STEP5"]}) != 3:
                raise ValueError("Choose a release tag distinct from intermediate tags")
            hpc = ROOT / "hpc.tar.gz"
            if hpc.is_file():
                shutil.copyfile(hpc, source / "hpc.tar.gz")
            metadata = work / "buildx"
            metadata.mkdir()
            env.update(METAINFER_BUILD_METADATA_DIR=str(metadata), BUILDX_METADATA_PROVENANCE="min")
            make(source, "image", env, work / "image.log")
            records = build_records(
                metadata, {"base": env["SINGLE"], "step5": env["WITH_STEP5"], "full": image}, commit
            )
            write_json(stage / "build-records.json", records)
            inspected = json.loads(output("docker", "image", "inspect", image))[0]
            image_id = inspected["Id"]
            if image_id != records["stages"]["full"]["image_id"]:
                raise ValueError("The serving tag changed after the build")
            env["IMAGE"] = image_id
            image_checks = ["verify", "smoke", "dsv41-scales"]
            for target in image_checks:
                make(source, target, env, work / f"{target}.log")
            if output("docker", "image", "inspect", "--format", "{{.Id}}", image) != image_id:
                raise ValueError("Image tag moved while the release was being checked")
            write_json(
                stage / "image.json",
                {
                    "revision": commit,
                    "version": version,
                    "tag": image,
                    "image_id": image_id,
                    "layers": inspected["RootFS"]["Layers"],
                    "platform": inspected["Os"] + "/" + inspected["Architecture"],
                    "checks": ["replay", "docs-check", *image_checks],
                },
            )
        checksums(stage)
        install_outputs(stage, destination, expected)
        print(f"Local artifacts: {destination}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-only", action="store_true")
    parser.add_argument("--image")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "dist")
    try:
        release(parser.parse_args())
    except (ValueError, OSError, subprocess.CalledProcessError, tarfile.TarError) as exc:
        sys.exit(f"release: {exc}")
