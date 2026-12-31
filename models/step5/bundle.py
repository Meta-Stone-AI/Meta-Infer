"""Extract only pinned inputs. Keep SGLang changes private to Step5 containers."""

import json
from pathlib import Path
from shutil import copyfile, copytree

from metainfer.overlay import digest

PACKAGE = "sgl-workspace/sglang/python/sglang/"
ASSETS = {"opt/meta-infer/step5-frontier/expert-location.json", "app/models/step5/warm_selection.py"}


def bundle(files, worker, root):
    output = root / "runtimes/step5"
    # Compose both stages once at build time. All "before" hashes refer
    # to the clean upstream tree, even when Step5 replaces a PD edit.
    pd = root / "runtimes/pd"
    changes = {}
    links = {}
    if pd.is_dir():
        copytree(pd, output)
        changes = json.loads((output / "files.json").read_text())
        links = json.loads((output / "links.json").read_text())
    for name, expected in files.items():
        if ".." in Path(name).parts or not (name.startswith(PACKAGE) or name in ASSETS):
            raise ValueError(f"unexpected Step5 input {name}")
        source = worker / name
        if name == "app/models/step5/warm_selection.py" and not source.exists():
            # The frozen worker image predates the model package layout.
            source = worker / "app/metainfer/warm_step5.py"
        if not source.is_file() or not source.resolve().is_relative_to(worker.resolve()):
            raise ValueError(f"missing or external Step5 input {name}")
        if digest(source) != expected:
            raise ValueError(f"incompatible Step5 input {name}")
        target = root / name
        if name not in ASSETS:
            before = digest(target)
            links.pop("/" + name, None)
            changes["/" + name] = [before, expected]
            target = output / "files" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        copyfile(source, target)
    output.mkdir(parents=True, exist_ok=True)
    (output / "files.json").write_text(json.dumps(changes, indent=2))
    (output / "links.json").write_text(json.dumps(links, indent=2))
    receipt = root / "runtimes/native/upstream.json"
    if receipt.is_file():
        upstream = json.loads(receipt.read_text())
        upstream.update({key: pair[0] for key, pair in changes.items()})
        receipt.write_text(json.dumps(upstream, indent=2))


if __name__ == "__main__":
    if not Path("/runtimes/pd/files.json").is_file():
        raise ValueError("rebuild docker/Dockerfile.base before adding Step5")
    bundle(json.loads(Path("models/step5/files.json").read_text()), Path("/worker"), Path("/"))
