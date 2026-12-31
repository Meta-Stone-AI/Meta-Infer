"""Check every GLM-5.4 stage independently, including its lazy kernel imports."""

import ast
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest

from metainfer.env_names import PROJECT_KEYS
from tools.install_glm54 import STAGES, install
from tools.prepare import digest

PACKAGE = Path(__file__).resolve().parents[1] / "models/glm54"
PATCHES = PACKAGE / "patches"
SOURCE = os.environ.get("METAINFER_GLM54_SOURCE_DIR")


class PrivateRuntimes(unittest.TestCase):
    def test_manifests_and_environment(self):
        used = set()
        settings = set()
        for stage in STAGES:
            entries = json.loads((PATCHES / f"{stage}.json").read_text())
            for target, (change,) in entries.items():
                self.assertTrue(target.startswith(("/sglang/", "/metainfer_glm54/")))
                self.assertNotIn("..", Path(target).parts)
                path = PATCHES / change["source"]
                self.assertTrue(path.resolve().is_relative_to(PATCHES / "src"))
                self.assertEqual(digest(path), change["source_sha256"])
                if change["method"] == "overlay":
                    self.assertIsNone(change["base_sha256"])
                    self.assertEqual(digest(path), change["output_sha256"])
                else:
                    self.assertEqual(change["method"], "patch")
                    self.assertTrue(change["base_sha256"])
                used.add(path)
                settings.update(re.findall(r"\bMETAINFER_GLM54_[A-Z0-9_]+", path.read_text()))
        self.assertEqual(
            used, {p for p in (PATCHES / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts}
        )
        registered = {k for k in PROJECT_KEYS if k.startswith("METAINFER_GLM54_")}
        self.assertEqual(settings, registered - {"METAINFER_GLM54_SOURCE_DIR", "METAINFER_GLM54_RUNTIME_DIR"})
        profile = (PACKAGE / "profiles/glm54-nvfp4.json").read_text()
        self.assertFalse(set(re.findall(r"\bMETAINFER_GLM54_[A-Z0-9_]+", profile)) - settings)

    @unittest.skipUnless(SOURCE, "set METAINFER_GLM54_SOURCE_DIR to replay against the upstream package")
    def test_replay_and_imports(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            install(Path(SOURCE), PATCHES, root)
            for stage in STAGES:
                for name in json.loads((PATCHES / f"{stage}.json").read_text()):
                    if not name.endswith(".py"):
                        continue
                    path = root / stage / name[1:]
                    tree = ast.parse(path.read_bytes(), filename=name)
                    compile(tree, name, "exec")
                    for node in ast.walk(tree):
                        if not isinstance(node, ast.ImportFrom) or not node.module:
                            continue
                        if node.module == "metainfer_glm54":
                            required = [alias.name for alias in node.names]
                        elif node.module.startswith("metainfer_glm54."):
                            required = [node.module.split(".")[1]]
                        else:
                            continue
                        for module in required:
                            self.assertTrue(
                                (root / stage / "metainfer_glm54" / f"{module}.py").is_file(),
                                (stage, name, module),
                            )
