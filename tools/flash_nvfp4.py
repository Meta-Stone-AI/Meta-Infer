"""Derive the standalone NVFP4 tree from the verified Flash FP8 stage."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

if __package__:
    from .prepare import digest, inside, prepare
else:
    from prepare import digest, inside, prepare


def install(root, source, pack):
    """Compose the shared intermediate and TP4 release in an isolated staging tree."""
    base = json.loads((source / "glm53-flash-fp8.json").read_text())
    inherited = json.loads((pack / "manifest.json").read_text())
    release_file = source / "glm53-flash-nvfp4.json"
    release = json.loads(release_file.read_text())
    final = inherited | release
    with TemporaryDirectory() as folder:
        work = Path(folder)
        # Verify intermediate hashes for every target shared by both patch series.
        for name, steps in inherited.items():
            if name in release and steps[-1]["output_sha256"] != release[name][0]["base_sha256"]:
                raise ValueError(f"disconnected NVFP4 patch chain: {name}")

        for name, steps in final.items():
            src = inside(root, name[1:])
            dst = inside(work, name[1:])
            if not src.exists():
                continue
            if name in base and digest(src) != base[name][-1]["output_sha256"]:
                raise ValueError(f"incorrect FP8 input for {name}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if name in base:
                dst.write_bytes(src.read_bytes().replace(b"\r\n", b"\n"))
            else:
                copyfile(src, dst)
        prepare(work, pack / "manifest.json")
        prepare(work, release_file)
        for name, steps in final.items():
            result = inside(work, name[1:])
            if digest(result) != steps[-1]["output_sha256"]:
                raise ValueError(f"incorrect NVFP4 output for {name}")
            if result.suffix == ".py":
                compile(result.read_bytes(), name, "exec")
        for name in final:
            dst = inside(root, name[1:])
            dst.parent.mkdir(parents=True, exist_ok=True)
            copyfile(inside(work, name[1:]), dst)
            for cached in dst.parent.glob(f"__pycache__/{dst.stem}.*.pyc"):
                cached.unlink()
    return {"targets": len(final), "verified": prepare(root, release_file, verify=True)}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["install"])
    cli.add_argument("--source", required=True, type=Path, help="optimizations directory")
    cli.add_argument("--pack", required=True, type=Path, help="models/glm53_flash/nvfp4")
    args = cli.parse_args()
    print(install(Path("/"), args.source, args.pack))
