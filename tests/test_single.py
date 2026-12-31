import hashlib
import json
from pathlib import Path
import unittest

from metainfer.plan import parser
from metainfer.serving import serve_plan
from models import registry


def request(name):
    return parser().parse_args(
        ["--model", name, "--role", "decode", "--host", "192.0.2.12", "--interface", "eth0", "--ib", "mlx5_0"]
    )


class SingleSource(unittest.TestCase):
    def test_decode(self):
        for name, row, key, width in [
            ("hy4", "432", "--speculative-dfly-block-size", "4"),
            ("glm53", "464", "--speculative-num-draft-tokens", "4"),
        ]:
            plan = serve_plan(request(name))
            argv, env = plan["argv"], plan["env"]
            self.assertEqual(argv[argv.index(key) + 1], width)
            self.assertEqual(env["METAINFER_KV_ROW_BYTES"], row)
            self.assertEqual(env["PYTHONPATH"], "/app:/sgl-workspace/sglang/python")
            self.assertIn("/" + name + "/decode/", env["TRITON_CACHE_DIR"])

    def test_adapter_boundary(self):
        class TestAdapter:
            def plan(self, request, model, profile, runtime):
                return dict(model=model.name, env=runtime)

        result = serve_plan(request("glm53"), adapters=lambda name: TestAdapter())
        self.assertEqual(result["env"]["METAINFER_ROLE"], "decode")
        self.assertNotIn("PYTHONPATH", result["env"])

    def test_invalid_role_and_legacy(self):
        with self.assertRaises(ValueError):
            registry()["hy4"].validate("standalone", True)
        registry()["glm53-flash-fp8"].validate("standalone", True)

    def test_sources(self):
        root = Path(__file__).resolve().parents[1]
        patches = root / "patches"
        from tools.prepare import pd_series

        manifest = pd_series(root)
        for series in manifest.values():
            for step in series:
                data = (root / step["source"]).read_bytes()
                self.assertEqual(hashlib.sha256(data).hexdigest(), step["source_sha256"])
        for path in json.loads((patches / "operators.json").read_text()).values():
            self.assertTrue((root / "kernels" / path).is_file(), path)

    def test_conditional_import_shadowing(self):
        from tools.check_dispatch import check_dispatch

        source = """from base import prepare
def run():
    if _mi_hy4:
        from hy4 import prepare
        return prepare()
    return prepare()
"""
        with self.assertRaisesRegex(ValueError, "prepare shadowed"):
            check_dispatch(source, "test")
        check_dispatch(
            source.replace(
                "import prepare\n        return prepare()", "import prepare as alt\n        return alt()"
            ),
            "test",
        )
