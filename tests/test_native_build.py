"""Exercise image assembly without a Docker daemon or model weights."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metainfer.overlay import activate_files, digest, FLAGS, KERNELS, ROOTS
from models.step5.bundle import bundle
from tools.bundle_variant import package, package_model


def write(root, name, content):
    target = root / name.lstrip("/")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)
    return target


class RuntimeAssembly(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.runtime = self.root / "runtimes"
        self.name = ROOTS[0] + "srt/example.py"
        self.flash = ROOTS[1] + "mla.py"
        self.operator = ROOTS[0] + "kernels/op.py"
        self.target = write(self.root, self.name, b"upstream")
        self.fi = write(self.root, self.flash, b"flash")
        self.kernel = write(self.root, KERNELS + "op.py", b"kernel")
        stage = self.root / "pd"
        receipts = {
            self.name: digest(write(stage, self.name, b"pd")),
            self.flash: digest(write(stage, self.flash, b"tuned")),
            FLAGS[1]: digest(write(stage, FLAGS[1], b"")),
            self.operator: digest(self.kernel),
        }
        op = stage / self.operator[1:]
        op.parent.mkdir(parents=True)
        op.symlink_to(KERNELS + "op.py")
        upstream = package(self.root, stage, "pd", receipts)
        ds = self.root / "ds"
        upstream.update(
            package(self.root, ds, "dsv41-flash", {self.name: digest(write(ds, self.name, b"ds"))})
        )
        write(self.runtime, "native/upstream.json", json.dumps(upstream).encode())

    def activate(self, model):
        activate_files(self.runtime / model, self.root)

    def test_flash_needs_a_verified_bundle(self):
        with self.assertRaisesRegex(ValueError, "missing runtime link inventory"):
            self.activate("glm53-flash-fp8")

    def test_native_and_flash_do_not_patch_the_base(self):
        for model in ("native", "glm53-flash-nvfp4", "glm53-flash-fp8"):
            if model != "native":
                package(self.root, self.root, model, {})
            self.activate(model)
            self.assertEqual(self.target.read_bytes(), b"upstream")
            self.assertEqual(self.fi.read_bytes(), b"flash")
            self.assertFalse((self.root / self.operator[1:]).is_symlink())
            self.assertFalse((self.root / FLAGS[1][1:]).exists())
        self.fi.write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "native runtime integrity"):
            self.activate("native")

    def test_operator_link_marker_and_cache(self):
        cache = write(self.root, ROOTS[0] + "srt/__pycache__/example.cpython-312.pyc", b"stale")
        self.activate("hy4")
        self.activate("hy4")
        self.assertEqual(self.target.read_bytes(), b"pd")
        self.assertEqual(self.fi.read_bytes(), b"tuned")
        self.assertFalse(cache.exists())
        self.assertTrue((self.root / self.operator[1:]).is_symlink())
        self.assertEqual((self.root / self.operator[1:]).resolve(), self.kernel)
        self.assertEqual((self.root / FLAGS[1][1:]).read_bytes(), b"")
        with self.assertRaisesRegex(ValueError, "native runtime integrity"):
            self.activate("native")

    def test_missing_inventory_fails_closed(self):
        (self.runtime / "pd/links.json").unlink()
        with self.assertRaisesRegex(ValueError, "link inventory"):
            self.activate("hy4")
        (self.runtime / "native/upstream.json").unlink()
        with self.assertRaisesRegex(ValueError, "native runtime inventory"):
            self.activate("glm53")

    def test_bad_operator_prevents_any_mutation(self):
        self.kernel.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            self.activate("glm53")
        self.assertEqual(self.fi.read_bytes(), b"flash")
        self.assertEqual(self.target.read_bytes(), b"upstream")

    def test_deepseek_uses_only_its_own_inputs(self):
        self.activate("dsv41-flash")
        self.assertEqual(self.target.read_bytes(), b"ds")
        self.assertEqual(self.fi.read_bytes(), b"flash")
        self.assertFalse((self.root / FLAGS[1][1:]).exists())

    def test_standalone_package_uses_only_its_own_overlay(self):
        folder = self.root / "models/demo/patches"
        source = write(folder, "replacement.py", b"demo")
        sha = digest(source)
        manifest = folder / "manifest.json"
        step = dict(
            method="overlay",
            source=source.name,
            source_sha256=sha,
            output_sha256=sha,
            base_sha256=digest(self.target),
        )
        manifest.write_text(json.dumps({self.name: [step]}))
        original = self.target.read_bytes()
        package_model(self.root, "demo", manifest)
        self.assertEqual(self.target.read_bytes(), original)
        self.activate("demo")
        self.assertEqual(self.target.read_bytes(), b"demo")

    def test_step5_replaces_pd_edits_before_activation(self):
        worker = self.root / "worker"
        files = {self.name[1:]: digest(write(worker, self.name, b"step5"))}
        bundle(files, worker, self.root)
        self.activate("native")
        self.activate("step5")
        self.activate("step5")
        self.assertEqual(self.target.read_bytes(), b"step5")
        self.assertEqual(self.fi.read_bytes(), b"tuned")
        self.assertTrue((self.root / self.operator[1:]).is_symlink())


class RealAssembly(unittest.TestCase):
    def test_upstream_replay(self):
        import os
        from shutil import copyfile, copytree
        from tools.prepare import prepare, pd_series

        if not all(os.getenv(k) for k in ("METAINFER_DSV41_SOURCE_DIR", "METAINFER_FLASHINFER_SOURCE_DIR")):
            self.skipTest(
                "set METAINFER_DSV41_SOURCE_DIR and METAINFER_FLASHINFER_SOURCE_DIR to upstream packages"
            )
        repo = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            base = root / "base"
            copytree(repo / "kernels", base / KERNELS[1:])
            sources = dict(
                zip(
                    ROOTS,
                    map(
                        Path,
                        [
                            os.environ["METAINFER_DSV41_SOURCE_DIR"],
                            os.environ["METAINFER_FLASHINFER_SOURCE_DIR"],
                        ],
                    ),
                )
            )
            variants = {
                "pd": repo,
                "dsv41-flash": repo / "models/deepseek/patches/manifest.json",
            }
            series = {
                k: pd_series(repo) if k == "pd" else json.loads(v.read_text()) for k, v in variants.items()
            }
            for targets in series.values():
                for name, steps in targets.items():
                    if steps[0]["base_sha256"] is None:
                        continue
                    prefix = next(k for k in ROOTS if name.startswith(k))
                    target = base / name[1:]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    copyfile(sources[prefix] / name[len(prefix) :], target)
            inventories = {}
            upstream = {}
            for model, manifest in variants.items():
                stage = root / model
                copytree(base, stage, ignore=lambda _, names: {"runtimes"})
                prepare(stage, manifest, series=series[model]) if model == "pd" else prepare(stage, manifest)
                receipts = {k: v[-1]["output_sha256"] for k, v in series[model].items()}
                if model == "pd":
                    for name, src in json.loads((repo / "patches/operators.json").read_text()).items():
                        target = stage / ROOTS[0][1:] / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.symlink_to(KERNELS + src)
                        receipts[ROOTS[0] + name] = digest(base / KERNELS[1:] / src)
                inventories[model] = receipts
                upstream.update(package(base, stage, model, receipts))
            write(base, "runtimes/native/upstream.json", json.dumps(upstream).encode())
            for name, variant in [
                ("native", None),
                ("hy4", "pd"),
                ("glm53", "pd"),
                ("dsv41-flash", "dsv41-flash"),
            ]:
                worker = root / ("worker-" + name)
                copytree(base, worker)
                activate_files(worker / "runtimes" / name, worker)
                for path, expected in (upstream | inventories.get(variant, {})).items():
                    self.assertEqual(digest(worker / path[1:]), expected, path)
