"""CPU-only checks for the isolated GLM-5.4 build context."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from models.glm54 import inputs
from tools.check_release_image import verify_glm54


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def tree_lock(name, executable=False, links=None):
    return {
        "files": 1,
        "sha256": digest(f"{digest('public')}  {name}\n"),
        "executables_sha256": digest(f"{name}\n" if executable else ""),
        "links": links or {},
    }


class Glm54Inputs(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "offline"
        self.output = self.root / "out"
        self.lock = {
            "sglang": tree_lock("header.h", links={"jit/header.h": "../header.h"}),
            "site-packages": tree_lock("compiler", executable=True),
            "bin/sgl-router": digest("public"),
        }
        self.image = (inputs.HERE / "base.lock").read_text().strip()
        (self.root / "base.lock").write_text(self.image)
        (self.root / "inputs.lock").write_text(json.dumps(self.lock))
        for name in ("bin/sgl-router", "site-packages/compiler", "sglang/header.h"):
            path = self.source / name
            path.parent.mkdir(parents=True)
            path.write_text("public")
            path.chmod(0o644 if name.endswith(".h") else 0o755)
        self.link = self.source / "sglang/jit/header.h"
        self.link.parent.mkdir()
        self.link.symlink_to("../header.h")
        config = patch.object(inputs, "HERE", self.root)
        config.start()
        self.addCleanup(config.stop)

    def test_private_runtime_is_rechecked_after_build(self):
        app = self.root / "app"
        package = app / "models/glm54"
        package.mkdir(parents=True)
        (package / "inputs.lock").write_text(json.dumps(self.lock))
        inputs.prepare(self.output, self.source)
        verify_glm54(self.output, app, {})
        for folder in ("site-packages/compiler", "bin/sgl-router"):
            path = self.output / folder
            path.write_text("different")
            with self.assertRaisesRegex(ValueError, "GLM-5.4"):
                verify_glm54(self.output, app, {})
            path.write_text("public")

    def test_offline_cli_filters_metadata_preserves_headers_and_never_calls_docker(self):
        self.output.mkdir()
        for name in ("sglang/.env", "sglang/a.pyc", "site-packages/direct_url.json", ".netrc"):
            (self.source / name).write_text("private")
        with (
            patch.dict(os.environ, METAINFER_GLM54_RUNTIME_DIR=str(self.source)),
            patch("sys.argv", ["inputs.py", "--output", str(self.output)]),
            patch.object(inputs, "extract_image") as docker,
        ):
            inputs.main()
            docker.assert_not_called()
        self.assertEqual(
            sorted(str(p.relative_to(self.output)) for p in self.output.rglob("*") if p.is_file()),
            ["bin/sgl-router", "sglang/header.h", "sglang/jit/header.h", "site-packages/compiler"],
        )
        header = self.output / "sglang/jit/header.h"
        self.assertEqual(os.readlink(header), "../header.h")
        self.assertEqual(header.read_text(), "public")
        self.assertTrue(os.access(self.output / "site-packages/compiler", os.X_OK))

    def test_changed_added_or_non_executable_input_leaves_output_empty(self):
        self.output.mkdir()
        for name in (
            "sglang/header.h",
            "site-packages/unexpected",
            "bin/sgl-router",
            "site-packages/compiler",
        ):
            with self.subTest(name=name):
                path = self.source / name
                if name.endswith("compiler"):
                    path.chmod(0o644)
                else:
                    path.write_text("changed")
                with self.assertRaisesRegex(ValueError, "inputs.lock"):
                    inputs.prepare(self.output, self.source)
                self.assertEqual(list(self.output.iterdir()), [])
                if name.endswith("unexpected"):
                    path.unlink()
                else:
                    path.write_text("public")

    def test_substituted_link_and_linked_source_directory_are_rejected(self):
        self.link.unlink()
        self.link.symlink_to("../../bin/sgl-router")
        with self.assertRaisesRegex(ValueError, "inputs.lock"):
            inputs.prepare(self.output, self.source)
        package = self.source / "site-packages"
        target = package.rename(self.root / "elsewhere")
        package.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "symlink"):
            inputs.prepare(self.output, self.source)
        self.assertFalse(self.output.exists())

    def test_output_cannot_replace_existing_files_or_overlap_input(self):
        self.output.mkdir()
        (self.output / "keep").write_text("existing")
        for dest in (self.output, self.source / "new"):
            with self.assertRaises(ValueError):
                inputs.prepare(dest, self.source)
        self.assertEqual((self.output / "keep").read_text(), "existing")

    def test_pinned_container_is_never_started_and_is_removed_on_copy_failure(self):
        error = subprocess.CalledProcessError(1, "docker cp")
        with (
            patch.object(subprocess, "check_output", return_value="test-id\n") as create,
            patch.object(subprocess, "run", side_effect=[error, None]) as run,
            self.assertRaises(subprocess.CalledProcessError),
        ):
            inputs.prepare(self.output, None)
        command = create.call_args.args[0]
        self.assertEqual(command[:2], ["docker", "create"])
        self.assertIn("--network=none", command)
        self.assertEqual(command[-1], self.image)
        self.assertRegex(self.image, r"^lmsysorg/sglang@sha256:[a-f0-9]{64}$")
        self.assertEqual([call.args[0][1] for call in run.call_args_list], ["cp", "rm"])
        run.assert_called_with(["docker", "rm", "-v", "test-id"], check=True)
        self.assertFalse(self.output.exists())
