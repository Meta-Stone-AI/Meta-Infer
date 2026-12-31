import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from metainfer.overlay import apply, digest
from metainfer.plan import parser
from metainfer.serving import serve_plan
from models import registry
from models.step5.bundle import ASSETS, PACKAGE, bundle


def request(role):
    return parser().parse_args(
        [
            "--model",
            "step5",
            "--role",
            role,
            "--host",
            "192.0.2.10",
            "--interface",
            "eth0",
            "--ib",
            "a,b,c,d",
            "--trust-remote-code",
        ]
    )


class Step5(unittest.TestCase):
    def test_roles(self):
        for role, expected in [("prefill", "abcdabcd"), ("decode", "aabbccdd")]:
            plan = serve_plan(request(role))
            argv = plan["argv"]
            mapping = json.loads(argv[argv.index("--disaggregation-ib-device") + 1])
            self.assertEqual(mapping, dict(zip("01234567", expected)))
            self.assertEqual(argv.count("--trust-remote-code"), 1)
            self.assertNotIn("METAINFER_KV_ROW_BYTES", plan["env"])
            self.assertEqual(plan["env"]["METAINFER_ROLE"], role)

    def test_host_reclaim_guard_only_on_prefill(self):
        key = "SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM"
        self.assertEqual(serve_plan(request("prefill"))["env"][key], "1")
        self.assertNotIn(key, serve_plan(request("decode"))["env"])

    def test_reject_unsafe_or_incompatible_launch(self):
        for key, value in [
            ("trust_remote_code", False),
            ("rank", 0),
            ("ib", "a,b,b,d"),
            ("host", "127.0.0.1"),
        ]:
            args = request("prefill")
            setattr(args, key, value)
            with self.assertRaises(ValueError):
                serve_plan(args)
        with self.assertRaises(ValueError):
            serve_plan(request("decode"), single=False)

    @patch("models.step5.precompile.subprocess.run")
    def test_prefill_only(self, run):
        precompile = registry()["step5"].before_worker
        precompile(serve_plan(request("decode")), {})
        plan = serve_plan(request("prefill"))
        precompile(plan, {"METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE": "0"})
        run.assert_not_called()
        precompile(plan, {})
        run.assert_called_once()
        self.assertTrue(run.call_args.kwargs["check"])
        self.assertTrue(run.call_args.args[0][-1].endswith("/models/step5/warm_selection.py"))

    def test_inventory(self):
        path = Path(__file__).resolve().parents[1] / "models/step5/files.json"
        files = json.loads(path.read_text())
        self.assertEqual(set(files) - {k for k in files if k.startswith(PACKAGE)}, ASSETS)
        self.assertEqual(sum(k.endswith(".so.cuda") for k in files), 7)
        for value in files.values():
            self.assertRegex(value, "^[0-9a-f]{64}$")

    def test_isolation_and_hash_checks(self):
        with TemporaryDirectory() as tmp:
            root, worker = Path(tmp) / "base", Path(tmp) / "worker"
            name = PACKAGE + "srt/example.py"
            for folder, content in [(root, "old"), (worker, "new")]:
                (folder / name).parent.mkdir(parents=True)
                (folder / name).write_text(content)
            with self.assertRaises(ValueError):
                bundle({name: "invalid"}, worker, root)
            with self.assertRaises(ValueError):
                bundle({PACKAGE + "../bad": "invalid"}, worker, root)
            bundle({name: digest(worker / name)}, worker, root)
            self.assertEqual((root / name).read_text(), "old")
            apply(root / "runtimes/step5", root)
            self.assertEqual((root / name).read_text(), "new")
