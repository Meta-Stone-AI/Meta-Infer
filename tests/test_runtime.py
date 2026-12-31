from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock
from mi_runtime.cache import bind_writer
from mi_runtime import validate_worker
from models import registry, profile_path


class RuntimeTest(TestCase):
    def test_worker(self):
        valid = dict(METAINFER_MODEL="hy4", METAINFER_ROLE="decode", METAINFER_KV_ROW_BYTES="432")
        validate_worker(valid)
        for bad in [
            dict(METAINFER_MODEL="other"),
            dict(METAINFER_ROLE="standalone"),
            dict(METAINFER_KV_ROW_BYTES="464"),
            dict(METAINFER_KV_ROW_BYTES=""),
        ]:
            with self.assertRaises(ValueError):
                validate_worker(valid | bad)

    def test_writer(self):
        kernel = SimpleNamespace(ROW_BYTES=432, store_rows=Mock())
        loader = lambda path: kernel
        hy = registry()["hy4"]
        writer = bind_writer(hy, "decode", 2, load=loader)
        buf = SimpleNamespace(shape=(16, 432), device=0, element_size=lambda: 1)
        writer.write(buf, buf, buf, buf)
        kernel.store_rows.assert_called_once_with(buf, buf, buf, buf, dcp_size=4, dcp_rank=2)
        with self.assertRaises(ValueError):
            bind_writer(hy, "prefill", 1, load=loader)
        with self.assertRaises(ValueError):
            bind_writer(registry()["glm53"], "decode", 0, load=loader)
        buf.shape = (16, 464)
        with self.assertRaises(ValueError):
            writer.write(buf, buf, buf, buf)

    def test_variant_preflight_and_restart(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import json
        from metainfer.overlay import apply, digest, ROOTS

        with TemporaryDirectory() as folder:
            root = Path(folder)
            bundle = root / "variant"
            key = ROOTS[0] + "file.py"
            target, src = root / key[1:], bundle / "files" / key[1:]
            for path in (target, src):
                path.parent.mkdir(parents=True)
            target.write_bytes(b"pd")
            src.write_bytes(b"ds")
            manifest = {key: [digest(target), digest(src)]}
            (bundle / "files.json").write_text(json.dumps(manifest))
            src.write_bytes(b"unverified")
            with self.assertRaises(ValueError):
                apply(bundle, root)
            self.assertEqual(target.read_bytes(), b"pd")
            src.write_bytes(b"ds")
            apply(bundle, root)
            apply(bundle, root)
            self.assertEqual(target.read_bytes(), b"ds")

    def test_flash_isolation(self):
        from unittest.mock import patch
        from metainfer.plan import parser, resolve

        args = parser().parse_args(["--model", "glm53-flash-fp8", "--numa", "0,0,1,1,2,2,3,3"])
        with patch.dict("os.environ", METAINFER_USE_UNIFIED_RUNTIME="1"):
            env = resolve(args)["env"]
            self.assertEqual(env["METAINFER_MODEL"], "glm53-flash-fp8")
            self.assertNotIn("METAINFER_KV_ROW_BYTES", env)

    def test_required_control_files(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from metainfer.__main__ import check_controls

        root = Path(__file__).resolve().parents[1]
        from tools.prepare import pd_series

        files = pd_series(root)
        links = json.loads((root / "patches/operators.json").read_text())
        targets = set(files) | {"/sgl-workspace/sglang/python/sglang/" + f for f in links}
        for name in ("hy4", "glm53"):
            profile = json.loads((profile_path(name)).read_text())
            for opt, path in profile["roles"]["prefill"]["env"].items():
                if opt.endswith("_CONTROL_FILE"):
                    self.assertIn(path, targets, opt)
        with TemporaryDirectory() as d:
            marker = Path(d) / "enabled"
            env = {
                "METAINFER_HY4_ENABLE_PREFILL_FUSED_INDEXER": "1",
                "METAINFER_HY4_PREFILL_FUSED_INDEXER_CONTROL_FILE": str(marker),
            }
            with self.assertRaisesRegex(ValueError, "fused prefill"):
                check_controls(dict(role="prefill", env=env))
            marker.touch()
            check_controls(dict(role="prefill", env=env))
