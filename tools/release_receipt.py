"""Bind the source checkout to a Docker image without importing a serving engine."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .build_context import inputs, profile_stage
else:
    from build_context import inputs, profile_stage

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("base", "step5", "flash", "all")
SGLANG_ROOT = "/sgl-workspace/sglang/python/sglang/"
KERNEL_ROOT = "/app/metainfer_kernels/"


def revision(root):
    if (root / ".git").exists():

        def git(*args):
            return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

        commit = git("rev-parse", "HEAD")
        if git("status", "--porcelain", "--untracked-files=no"):
            commit += "-dirty"
        return commit
    path = root / ".git_archival.txt"
    commit = path.read_text(encoding="utf-8").strip() if path.is_file() else ""
    # git archive substitutes the commit ID. Plain source copies have no Git identity.
    return commit if re.fullmatch("[a-f0-9]{40}", commit) else "unknown"


def load(root, name):
    return json.loads((root / name).read_text(encoding="utf-8"))


def receipt(root, variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown build variant: {variant}")
    files = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in inputs(root)}
    version = (root / "VERSION").read_text(encoding="utf-8").strip()
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:-[a-zA-Z0-9.-]+)?", version):
        raise ValueError("Expected a semantic version in VERSION")
    bases = {"native": (root / "base.lock").read_text(encoding="utf-8").strip()}
    if variant in ("all", "flash"):
        bases["glm54"] = (root / "models/glm54/base.lock").read_text(encoding="utf-8").strip()
    for image in bases.values():
        if not re.fullmatch(r"[^\s]+@sha256:[a-f0-9]{64}", image):
            raise ValueError("Base images must use immutable digests")
    return {
        "schema": 1,
        "revision": revision(root),
        "version": version,
        "variant": variant,
        "base_images": bases,
        "inputs": files,
    }


def expected_image(root, variant="all"):
    identity = receipt(root, variant)
    source = identity["inputs"]
    app = {}
    for name, digest in source.items():
        if Path(name).match("models/*/profiles/*.json"):
            stage = profile_stage(name)
            if (
                stage == "base"
                or variant == "all"
                or (stage == "full" and variant == "flash")
                or (stage == "step5" and variant == "step5")
            ):
                app["profiles/" + Path(name).name] = digest
            continue
        if (
            name.startswith("models/")
            and len(name.split("/")) > 2
            and name.split("/")[2] in {"optimizations", "patches", "build_inputs.txt"}
        ):
            continue
        if name.startswith(("metainfer/", "engine/", "models/", "mi_runtime/")):
            app[name] = digest
        elif name.startswith("kernels/"):
            app["metainfer_kernels/" + name.removeprefix("kernels/")] = digest
        elif name in (
            "VERSION",
            "LICENSE",
            "NOTICE",
            "tools/warmup_hy4.py",
            "tools/warmup_deepseek.py",
        ):
            app[name] = digest
    app["LICENSE-BSD-3-Clause"] = source["patches/common/LICENSE-BSD-3-Clause"]
    if variant in ("all", "step5"):
        for path, digest in load(root, "models/step5/files.json").items():
            if path.startswith("app/"):
                app[path.removeprefix("app/")] = digest
    links = {}
    if __package__:
        from .prepare import pd_series
    else:
        from prepare import pd_series
    manifests = {"pd": {k: v[-1]["output_sha256"] for k, v in pd_series(root).items()}}
    for path in source:
        if not Path(path).match("models/*/profiles/*.json") or profile_stage(path) != "base":
            continue
        name = Path(path).stem
        if name in ("glm53", "hy4"):
            continue
        manifest = Path(path).parents[1] / "patches/manifest.json"
        targets = load(root, manifest) if manifest.as_posix() in source else {}
        manifests[name] = {key: series[-1]["output_sha256"] for key, series in targets.items()}
        for role in ("prefill", "decode"):
            extra = manifest.parent / role / "manifest.json"
            if extra.as_posix() in source:
                manifests[f"{name}/roles/{role}"] = {
                    key: series[-1]["output_sha256"] for key, series in load(root, extra).items()
                }
    for name, implementation in load(root, "patches/operators.json").items():
        target = SGLANG_ROOT + name
        links[target] = KERNEL_ROOT + implementation
        manifests["pd"][target] = source["kernels/" + implementation]
    expected = {"receipt": identity, "app": app, "links": links, "outputs": manifests}
    if variant in ("all", "flash"):
        manifests["glm54-nvfp4"] = {}
        expected["glm54"] = {
            stage: {
                name: steps[-1]["output_sha256"]
                for name, steps in load(root, f"models/glm54/patches/{stage}.json").items()
            }
            for stage in ("boundary", "loop", "decode")
        }
    return expected


def checked_image(image, expected):
    # Resolve a mutable tag once and keep using the same immutable ID for all checks.
    inspected = json.loads(subprocess.check_output(["docker", "image", "inspect", image]))[0]
    labels = inspected["Config"].get("Labels") or {}
    for field in ("revision", "version"):
        if labels.get("org.opencontainers.image." + field) != expected["receipt"][field]:
            raise ValueError(f"Image {field} does not match the checkout")
    program = (ROOT / "tools/check_release_image.py").read_text(encoding="utf-8")
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "-i",
            "--pull=never",
            "--network",
            "none",
            "-e",
            "NVIDIA_VISIBLE_DEVICES=void",
            "--entrypoint",
            "/usr/bin/python3",
            inspected["Id"],
            "-B",
            "-c",
            program,
        ],
        input=json.dumps(expected),
        text=True,
        check=True,
        stdout=sys.stderr,
    )
    return inspected["Id"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create")
    create.add_argument("--output", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--image", required=True)
    for cmd in (create, verify):
        cmd.add_argument("--variant", choices=VARIANTS, default="all")
    args = parser.parse_args()
    if args.command == "create":
        data = receipt(ROOT, args.variant)
        args.output.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    else:
        print(checked_image(args.image, expected_image(ROOT, args.variant)))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"release receipt: {exc}")
