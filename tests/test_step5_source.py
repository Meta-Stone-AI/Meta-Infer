"""CPU-only integrity tests for the Step5 source build."""

from tools.prepare import pd_series

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import runpy
from unittest.mock import patch

from models.step5.build import MAP, PACKAGE, PROFILE, SOURCE, checked, restore


def sha(data):
    return hashlib.sha256(data).hexdigest()


class Step5Source(unittest.TestCase):
    def test_decode_replica_plan(self):
        # Exercise the real file reader and EP8 layout without loading the GPU library.
        directory = SOURCE / "python/srt/models"
        manifest = json.loads((PROFILE / "files.json").read_text())
        name = "srt/models/step5_placement.json"
        checked(SOURCE / "python", name, manifest[PACKAGE + name])
        with patch.dict("sys.modules", {"torch": object()}):
            balance = runpy.run_path(str(directory / "step5_balance.py"))
        plan = balance["_plan"]()
        self.assertEqual(set(map(int, plan["slots"])), set(range(3, 91)))
        for layer, slots in plan["slots"].items():
            with self.subTest(layer=layer):
                self.assertEqual(len(slots[0]), plan["extra"])
                mapping, table = balance["layout"](slots)
                self.assertEqual(len(table), 352)
                self.assertEqual(sum(map(len, mapping)), 352 + 8 * plan["extra"])

    def test_release_inputs(self):
        files = json.loads((PROFILE / "files.json").read_text())
        patches = json.loads((SOURCE / "patches.json").read_text())
        checked(SOURCE, "expert-location.json", files[MAP])
        pd = pd_series(PROFILE.parents[1])
        for name, info in patches.items():
            checked(SOURCE / "patches", name + ".patch", info["patch"])
            self.assertIn(PACKAGE + name, files)
            if info["base"] == "pd":
                self.assertEqual(pd["/" + PACKAGE + name][-1]["output_sha256"], info["before"])
            else:
                self.assertIn(info["base"], ("upstream", "preview"))
        for path in (SOURCE / "python").rglob("*.py"):
            name = str(path.relative_to(SOURCE / "python"))
            key = name if name.startswith("app/") else PACKAGE + name
            self.assertNotIn(name, patches)
            self.assertEqual(sha(path.read_bytes()), files[key])
            compile(path.read_bytes(), name, "exec")
        for line in (SOURCE / "cuda.sha256").read_text().splitlines():
            expected, name = line.split()
            checked(SOURCE / "cuda", name, expected)
        compiled = {}
        for line in (SOURCE / "libs.sha256").read_text().splitlines():
            expected, name = line.split()
            compiled[PACKAGE + name] = expected
        self.assertEqual(compiled, {k: v for k, v in files.items() if k.endswith(".so.cuda")})

    def test_preview_replay(self):
        with TemporaryDirectory() as work:
            base = Path(work)
            source = base / "source"
            inputs, output = base / "extra", base / "output"
            (source / "python").mkdir(parents=True)
            inputs.mkdir()
            data = {MAP: b"[]", PACKAGE + "local.py": b"n = 1", PACKAGE + "ext.py": b"n = 2"}
            files = {key: sha(value) for key, value in data.items()}
            (source / "expert-location.json").write_bytes(data[MAP])
            (source / "python/local.py").write_bytes(data[PACKAGE + "local.py"])
            (inputs / "ext.py").write_bytes(data[PACKAGE + "ext.py"])
            restore(files, {}, source, inputs, {}, output)
            for name, value in data.items():
                self.assertEqual((output / name).read_bytes(), value)
            for layer in ("upstream", "pd"):
                with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, "preview shadows"):
                    restore(files, {}, source, inputs, {layer: inputs}, output)
            (inputs / "ext.py").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                restore(files, {}, source, inputs, {}, output)

    def test_exact_patch_baseline(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "patches").mkdir()
            patch = b"--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-old\n+new\n"
            (root / "patches/a.py.patch").write_bytes(patch)
            (root / "a.py").write_bytes(b"old\n")
            files = {PACKAGE + "a.py": sha(b"new\n")}
            patches = {"a.py": {"base": "pd", "before": sha(b"old\n"), "patch": sha(patch)}}
            restore(files, patches, root, root, {"pd": root}, root / "output")
            (root / "a.py").write_bytes(b"other\n")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                restore(files, patches, root, root, {"pd": root}, root / "output")

    def test_symlink_escape(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            (root / "external").write_bytes(b"x")
            (root / "input").mkdir()
            (root / "input/link").symlink_to(root / "external")
            with self.assertRaisesRegex(ValueError, "external"):
                checked(root / "input", "link", sha(b"x"))

    def test_public_source_replay(self):
        """Use pristine checkouts, including the files shared with PD."""
        import os
        import shutil
        from tools.prepare import prepare

        if not (os.getenv("METAINFER_DSV41_SOURCE_DIR") and os.getenv("METAINFER_STEP5_PREVIEW_SOURCE_DIR")):
            self.skipTest(
                "set METAINFER_DSV41_SOURCE_DIR and METAINFER_STEP5_PREVIEW_SOURCE_DIR to pristine package directories"
            )
        upstream = Path(os.environ["METAINFER_DSV41_SOURCE_DIR"])
        preview = Path(os.environ["METAINFER_STEP5_PREVIEW_SOURCE_DIR"])
        files = json.loads((PROFILE / "files.json").read_text())
        patches = json.loads((SOURCE / "patches.json").read_text())
        context = PROFILE.parents[1]
        manifest = pd_series(context)
        with TemporaryDirectory() as work:
            root = Path(work).resolve()
            pd = root / PACKAGE
            subset = {}
            for name, patch in patches.items():
                if patch["base"] != "pd":
                    continue
                target = "/" + PACKAGE + name
                subset[target] = manifest[target]
                if subset[target][0]["base_sha256"]:
                    (pd / name).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(upstream / name, pd / name)
                for change in subset[target]:
                    src = change["source"]
                    (root / src).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(context / src, root / src)
            selection = root / "manifest.json"
            selection.write_text(json.dumps(subset))
            prepare(root, selection)
            restore(
                files,
                patches,
                SOURCE,
                preview,
                {"upstream": upstream, "pd": pd, "preview": preview},
                root / "worker",
            )
            worker = root / "worker"
            self.assertEqual(
                {str(path.relative_to(worker)) for path in worker.rglob("*.py")},
                {name for name in files if name.endswith(".py")},
            )
            self.check_decode_window(worker / PACKAGE / "srt")

    def check_decode_window(self, source):
        """Exercise the reconstructed cache policy without loading GPU libraries."""
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock

        def method(path, name, **namespace):
            tree = ast.parse((source / path).read_text())
            node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
            exec("from __future__ import annotations\n" + ast.unparse(node), namespace)
            return namespace[name]

        validators = method(
            "mem_cache/unified_cache/unified_tree_core.py",
            "_create_match_validators",
            ComponentType=SimpleNamespace(SWA="swa"),
        )
        tree = Mock()
        tree.components = [
            Mock(component_type=k, create_match_validator=Mock(return_value=k))
            for k in ("full", "swa", "mamba")
        ]
        for model, fresh, heterogeneous, require_swa in [
            ("step5", True, True, False),
            ("step5", False, True, True),
            ("step5", True, False, True),
            ("other", True, True, True),
        ]:
            with self.subTest(model=model, fresh=fresh, heterogeneous=heterogeneous):
                match = Mock()
                acquire = method(
                    "disaggregation/decode.py",
                    "_match_prefix_and_lock",
                    _step5_model=model,
                    match_kv_cache=match,
                    pre_alloc_fill_len=lambda req: len(req.origin_input_ids),
                )
                queue = Mock(tree_cache=tree)
                queue._uses_swa_tail_prealloc.return_value = fresh
                queue._window_tails.return_value = {"swa": 512}
                queue.kv_manager.kv_args.step5_heterogeneous = heterogeneous
                req = SimpleNamespace(origin_input_ids=range(524288))
                acquire(queue, req)
                self.assertEqual(match.call_args.kwargs["max_prefix_len"], 523776 if fresh else None)
                self.assertIs(match.call_args.kwargs["require_swa"], require_swa)
                tree.lock.assert_called_with(match.return_value.last_device_node)
                expected = ("full", "swa", "mamba") if require_swa else ("full", "mamba")
                for device_only in (True, False):
                    params = SimpleNamespace(require_swa=require_swa)
                    self.assertEqual(validators(tree, params, device_only), expected)
