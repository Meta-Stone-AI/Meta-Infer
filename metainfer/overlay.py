"""Select a verified file set in a container's private writable layer."""

import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile

ROOTS = ("/sgl-workspace/sglang/python/sglang/", "/opt/sglang/lib/python3.12/site-packages/flashinfer/")
FLASH_HOOKS = (
    "/opt/sglang/lib/python3.12/site-packages/zz_metainfer_measured_pcie.pth",
    "/opt/sglang/lib/python3.12/site-packages/zz_metainfer_sm12x.pth",
)
ROOTS += ("/opt/meta-infer/glm_flash/", "/usr/share/licenses/metainfer-glm53-flash-tp4-c/")
FLAGS = ("/hy4-align/control/arm", "/opt/meta-infer/controls/hy4/fused_prefill_indexer.enabled") + FLASH_HOOKS
KERNELS = "/app/metainfer_kernels/"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def apply(bundle, root=Path("/")):
    """Preflight all inputs first. Re-running after partial installation is safe."""
    manifest = json.loads((bundle / "files.json").read_text())
    mapping = bundle / "links.json"
    links = json.loads(mapping.read_text()) if mapping.is_file() else {}
    changes = []
    for name, (before, after) in manifest.items():
        if ".." in Path(name).parts or not (name.startswith(ROOTS) or name in FLAGS):
            raise ValueError(f"unexpected runtime path {name}")
        target = root / name[1:]
        source = bundle / "files" / name[1:]
        actual = digest(target)
        link = links.get(name)
        if link:
            if not link.startswith(KERNELS) or ".." in Path(link).parts or not after:
                raise ValueError(f"unexpected operator link {link}")
            source = root / link[1:]
        if actual == after and (not link or (target.is_symlink() and target.readlink() == source)):
            continue
        if actual != before or digest(source) != after:
            raise ValueError(f"runtime integrity check failed for {name}")
        changes.append((source, target, after, link))
    for source, target, after, link in changes:
        if after is None:
            target.unlink()
        else:
            target.parent.mkdir(exist_ok=True, parents=True)
            tmp = target.with_name(target.name + ".mi-tmp")
            tmp.unlink(missing_ok=True)
            if link:
                tmp.symlink_to(source)
            else:
                copyfile(source, tmp)
            os.replace(tmp, target)
        if target.suffix == ".py":
            for cached in (target.parent / "__pycache__").glob(target.stem + ".*.pyc"):
                cached.unlink()
        if digest(target) != after:
            raise ValueError(f"could not activate {target}")


def activate_files(runtime, root=Path("/")):
    """Use verified model deltas in unified images and complete trees in legacy images."""
    receipt = runtime.parent / "native/upstream.json"
    if receipt.parent.is_dir() and not receipt.is_file():
        raise ValueError("missing native runtime inventory")
    if runtime.name == "native":
        upstream = json.loads(receipt.read_text())
        if not upstream:
            raise ValueError("missing native runtime inventory")
        for name, expected in upstream.items():
            target = root / name[1:]
            if digest(target) != expected or (expected is None and target.is_symlink()):
                raise ValueError(f"native runtime integrity check failed for {name}")
        return
    if receipt.is_file():
        bundle = runtime.parent / "pd" if runtime.name in ("hy4", "glm53") else runtime
        if not (bundle / "links.json").is_file():
            raise ValueError(f"missing runtime link inventory for {runtime.name}")
        apply(bundle, root)
    elif (runtime / "files.json").is_file():
        apply(runtime, root)
