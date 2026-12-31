"""A new package can be planned without editing a central list."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ModelDiscovery(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        package = self.root / "models/demo"
        (package / "profiles").mkdir(parents=True)
        for filename in ("__init__.py", "detection.py"):
            shutil.copyfile(ROOT / "models" / filename, package.parent / filename)
        self.declaration = package / "__init__.py"
        self.declaration.write_text(
            "from models import Model, Signature\n"
            'MODEL = Model("demo", None, None, None, ("standalone",), ())\n'
        )
        params = dict(gpus=1, port=30000, options={"--tp-size": ["1"]}, env={})
        (package / "profiles/demo.json").write_text(
            json.dumps(dict(release="demo", roles=dict(standalone=params)))
        )
        self.checkpoint = self.root / "checkpoint"
        self.checkpoint.mkdir()
        metadata = dict(
            model_type="demo",
            num_hidden_layers=24,
            hidden_size=1024,
            quantization_config={"quant_method": "fp8"},
        )
        (self.checkpoint / "config.json").write_text(json.dumps(metadata))

    def cli(self, *args, error=None):
        result = subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "metainfer",
                "--dry-run",
                "--model-path",
                str(self.checkpoint),
                *args,
            ],
            cwd=self.root,
            env={**os.environ, "PYTHONPATH": str(ROOT)},
            capture_output=True,
            text=True,
        )
        if error:
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(error, result.stderr)
            return
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def test_package_only(self):
        self.assertTrue(self.cli("--list-models")["profiles"]["demo"]["profile"])
        plan = self.cli("--model", "demo")
        self.assertEqual(plan["env"]["METAINFER_MODEL"], "demo")
        self.assertEqual(plan["role"], "standalone")
        self.assertIn("sglang.launch_server", plan["argv"])
        self.assertEqual(plan["argv"][-2:], ["--tp-size", "1"])
        self.assertEqual(self.cli()["model"], "native")

    def test_optional_signature(self):
        self.declaration.write_text(
            "from models import Model, Signature\n"
            'MODEL = Model("demo", None, None, None, ("standalone",), (), '
            'signature=Signature(("DemoForCausalLM",), ("demo",), 24, 1024, "fp8"))\n'
        )
        self.assertEqual(self.cli()["model"], "demo")

    def test_packaged_profiles_are_authoritative(self):
        (self.root / "profiles").mkdir()
        self.assertFalse(self.cli("--list-models")["profiles"]["demo"]["profile"])
        self.cli("--model", "demo", error="not packaged")

    def test_duplicate_name(self):
        second = self.root / "models/other"
        second.mkdir()
        shutil.copyfile(self.declaration, second / "__init__.py")
        self.cli("--list-models", error="duplicate or reserved model name")

    def test_package_build_needs_no_central_manifest_edit(self):
        from tools import build_context as context
        from tools.bundle_variant import package_model
        from metainfer.overlay import activate_files
        from unittest.mock import patch
        import io
        import tarfile

        root = self.root.resolve()
        (root / ".git").touch()
        (root / "tools").mkdir()
        (root / "VERSION").write_text("1.0.0")
        index = root / context.MANIFEST
        index.touch()
        (root / "hpc.tar.gz").write_bytes(b"temporary")
        (root / ".release").mkdir()
        (root / ".release/receipt.json").write_text("{}")
        names = ["VERSION", "models/__init__.py", "models/detection.py", context.MANIFEST]
        with patch.object(context, "tracked", return_value=sorted(names)):
            context.inputs(root, write=True)
        previous = index.read_bytes()
        names.extend(["models/demo/__init__.py", "models/demo/profiles/demo.json"])
        with patch.object(context, "tracked", return_value=sorted(names)):
            context.inputs(root, write=True)
        self.assertEqual(index.read_bytes(), previous)
        names.append("models/demo/build_inputs.txt")
        stream = io.BytesIO()
        with patch.object(context, "tracked", return_value=sorted(names)):
            context.archive(root, "base", root, stream)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            self.assertIn("models/demo/__init__.py", archive.getnames())
            self.assertIn("profiles/demo.json", archive.getnames())
        package_model(root, "demo", root / "models/demo/patches/manifest.json")
        activate_files(root / "runtimes/demo", root)
        self.assertEqual(json.loads((root / "runtimes/demo/files.json").read_text()), {})
