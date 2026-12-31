"""Build independent runtime changes against the pinned, untouched base."""

import json
from pathlib import Path
from shutil import copyfile

from metainfer.overlay import FLAGS, KERNELS, ROOTS, digest


def package(root, variant, name, receipts):
    bundle = root / "runtimes" / name
    bundle.mkdir(parents=True, exist_ok=True)
    changes = {}
    links = {}
    for target, expected in sorted(receipts.items()):
        if ".." in Path(target).parts or not (target.startswith(ROOTS) or target in FLAGS):
            raise ValueError(f"unexpected target {target}")
        source = variant / target[1:]
        before = digest(root / target[1:])
        if source.is_symlink():
            # BuildKit mounts the build stage under /pd. Absolute operator
            # links refer to the kernel tree copied to /app in the final image.
            link = str(source.readlink())
            if not link.startswith(KERNELS) or ".." in Path(link).parts:
                raise ValueError(f"unexpected operator link {link}")
            links[target] = link
            source = root / link[1:]
        if not expected or digest(source) != expected:
            raise ValueError(f"unverified build input {target}")
        changes[target] = [before, expected]
        if target not in links and before != expected:
            path = bundle / "files" / target[1:]
            path.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, path)
    (bundle / "files.json").write_text(json.dumps(changes, indent=2))
    (bundle / "links.json").write_text(json.dumps(links, indent=2))
    print(name, "verified inputs:", len(changes))
    return {key: pair[0] for key, pair in changes.items()}


def package_model(base, name, manifest):
    """Build a model-private overlay from the untouched engine, including empty overlays."""
    from tempfile import TemporaryDirectory

    if __package__:
        from .prepare import prepare, inside
    else:
        from prepare import prepare, inside
    with TemporaryDirectory() as work:
        stage = Path(work)
        targets = json.loads(manifest.read_text()) if manifest.exists() else {}
        for target in targets:
            if not target.startswith(ROOTS) or ".." in Path(target).parts:
                raise ValueError(f"unexpected target {target}")
            source = inside(base, target[1:])
            if source.is_file():
                dst = stage / target[1:]
                dst.parent.mkdir(parents=True, exist_ok=True)
                copyfile(source, dst)
        if targets:
            prepare(stage, manifest)
        return package(base, stage, name, {k: v[-1]["output_sha256"] for k, v in targets.items()})


if __name__ == "__main__":
    base = Path("/")
    for runtime in ("native", "hy4", "glm53"):
        (base / "runtimes" / runtime).mkdir(parents=True, exist_ok=True)
    upstream = package(base, Path("/pd"), "pd", json.loads(Path("/app/single-receipts.json").read_text()))
    upstream.update(
        package(
            base, Path("/ds"), "dsv41-flash", json.loads(Path("/ds/app/deepseek-receipts.json").read_text())
        )
    )
    from models import load, package_path

    profiles = sorted(Path("/app/profiles").glob("*.json"))
    for profile in profiles:
        name = profile.stem
        model, config = load(name)
        if set(config["roles"]) != set(model.roles):
            raise ValueError(f"profile roles do not match {name}")
        if name not in {"hy4", "glm53", "dsv41-flash"}:
            manifest = Path("/model-sources") / package_path(name).name / "patches/manifest.json"
            common = package_model(base, name, manifest)
            upstream.update(common)
            for role in model.role_overlays:
                if role not in model.roles or role not in ("prefill", "decode"):
                    raise ValueError(f"invalid overlay role: {role}")
                extra = manifest.parent / role / "manifest.json"
                if not extra.is_file():
                    raise ValueError(f"missing overlay manifest for {name}/{role}")
                changes = package_model(base, f"{name}/roles/{role}", extra)
                if not changes or common.keys() & changes.keys():
                    raise ValueError(f"empty or overlapping role overlay: {name}/{role}")
                upstream.update(changes)
    Path("/runtimes/native/upstream.json").write_text(json.dumps(upstream, indent=2))
