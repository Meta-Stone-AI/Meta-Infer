"""CPU tests. METAINFER_DSV41_SOURCE_DIR points to an unpatched 168f85b3 python/sglang."""

import ast
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from metainfer.plan import parser
from metainfer.serving import serve_plan
from models import load
from models.deepseek import MODEL, unified_profile
from tools.deepseek_install import COMMIT, PACKAGE, install
from tools.prepare import digest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "models/deepseek/patches/manifest.json"


def request(*args):
    return parser().parse_args(["--model", MODEL.name, *args])


class DeepSeek(unittest.TestCase):
    def test_plan(self):
        args = request("--trust-remote-code")
        plan = serve_plan(args)
        argv, env = plan["argv"], plan["env"]
        self.assertEqual(plan["gpus_per_container"], 8)
        self.assertEqual(plan["role"], "standalone")
        self.assertEqual(env["METAINFER_MODEL"], MODEL.name)
        self.assertNotIn("METAINFER_KV_ROW_BYTES", env)
        self.assertNotIn("SGLANG_RELEASE_ROOT", env)
        self.assertNotIn("SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE", env)
        self.assertNotIn("METAINFER_DSV41_ENABLE_VISION_CP_DSPARK_REPLAY", env)
        self.assertIn("--enable-cp-decode-attn-tp", argv)
        self.assertNotIn("--enable-dp-lm-head", argv)
        self.assertEqual(json.loads(argv[argv.index("--engram-config") + 1]), {"placement": "cpu"})
        self.assertEqual(argv[argv.index("--speculative-algorithm") + 1], "DSPARK")
        self.assertEqual(int(argv[argv.index("--speculative-dspark-block-size") + 1]) + 1, 6)
        self.assertEqual(env["METAINFER_DSV41_ENABLE_CP_AR_QUANT"], "1")
        self.assertTrue(env["SGLANG_CACHE_DIR"].endswith("/dsv41-flash/standalone/sglang"))
        legacy = serve_plan(args, single=False)
        self.assertNotIn("--engram-config", legacy["argv"])
        self.assertEqual(legacy["env"]["SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE"], "1")

    def test_role_and_checkpoint_consent(self):
        with self.assertRaisesRegex(ValueError, "trust-remote-code"):
            serve_plan(request())
        with self.assertRaisesRegex(ValueError, "standalone"):
            serve_plan(request("--role", "decode", "--trust-remote-code"))

    def test_incompatible_profile(self):
        for key in ("--speculative-dspark-block-size", "--attn-cp-size", "--ep-size"):
            _, profile = load(MODEL.name)
            profile["roles"]["standalone"]["options"][key] = ["2"]
            with self.assertRaisesRegex(ValueError, key):
                unified_profile(profile)

    def check_prefill_admission(self, path):
        # Exercise the new pure decision function without importing GPU libraries.
        (fn,) = [
            n
            for n in ast.walk(ast.parse(path.read_text()))
            if isinstance(n, ast.FunctionDef) and n.name == "_defer_for_decode"
        ]
        ns = {"ScheduleBatch": object}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), str(path), "exec"), ns)
        import runpy
        from unittest.mock import patch

        with patch("pathlib.Path.mkdir"):
            policy = SimpleNamespace(**runpy.run_path(str(path.parents[1] / "dsv41_schedule.py")))
        policy.CONFIG.update(coalesce=12, active=2, burst=6, delay_min=1024)
        self.assertEqual(policy.slots(32768, 2), 8)
        self.assertEqual(policy.slots(32768, 1), 0)
        scheduler = SimpleNamespace(
            _prefill_decode_interval_remaining=8,
            _prefill_wait_steps=0,
            _prefill_policy=policy,
            chunked_req=None,
            waiting_queue=[SimpleNamespace(origin_input_ids=range(1024))],
        )
        batch = SimpleNamespace(is_empty=lambda: False, is_prefill_only=False, batch_size=lambda: 2)

        def defer():
            return ns["_defer_for_decode"](scheduler, batch)

        self.assertEqual([defer() for _ in range(21)], [True] * 20 + [False])
        policy.CONFIG.update(coalesce=0)
        self.assertFalse(defer())
        policy.CONFIG.update(coalesce=12)
        scheduler.chunked_req = object()
        self.assertFalse(defer())
        scheduler.chunked_req = None
        scheduler.waiting_queue[0].origin_input_ids = range(128)
        self.assertFalse(defer())
        scheduler._prefill_decode_interval_remaining = 8
        batch.is_empty = lambda: True
        self.assertFalse(defer())
        self.assertEqual(scheduler._prefill_decode_interval_remaining, 0)

    def check_cp_scale_layout(self, path):
        # Exercise the actual scale guard without importing FlashInfer or CUDA.
        nodes = list(ast.walk(ast.parse(path.read_text())))
        (guard,) = [
            node
            for node in nodes
            if isinstance(node, ast.If)
            and any(isinstance(n, ast.Name) and n.id == "scale_rows" for n in ast.walk(node.test))
        ]
        assignments = [
            node
            for node in nodes
            if isinstance(node, ast.Assign)
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id in {"scale_rows", "scale_cols"}
        ]
        code = compile(ast.Module(body=[*assignments, guard], type_ignores=[]), str(path), "exec")
        for rows in (128, 129, 192, 256, 1088):
            expected = ((rows + 127) // 128) * 128 * 160
            x = SimpleNamespace(shape=(rows, 5120))
            scale = SimpleNamespace(dtype="uint8", is_contiguous=lambda: True, numel=lambda: expected)
            ns = dict(torch=SimpleNamespace(uint8="uint8"), x=x, input_sf=scale)
            exec(code, ns)
            for size in (expected - 1, expected + 1):
                scale.numel = lambda: size
                with self.assertRaisesRegex(ValueError, "invalid MXFP8 CP scale layout"):
                    exec(code, ns)

    def check_verify_graph(self, path):
        # Evaluate the installed selector without importing CUDA dependencies.
        (selector,) = [
            node.value
            for node in ast.walk(ast.parse(path.read_text()))
            if isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "use_sharded_index" for t in node.targets)
        ]
        code = compile(ast.Expression(selector), str(path), "eval")
        runner = SimpleNamespace(
            spec_algorithm=SimpleNamespace(is_dspark=lambda: True),
            model_config=SimpleNamespace(hf_text_config=SimpleNamespace(model_type="deepseek_v41")),
            is_draft_worker=False,
            device="cuda",
            gpu_id=0,
        )
        parallel = SimpleNamespace(tp_size=8, attn_cp_size=8, attn_dp_size=1, pp_size=1, moe_ep_size=4)
        graph = SimpleNamespace(capture_forward_mode="verify", captured_req_width=6)
        index = SimpleNamespace(MODE="tp8-sparse-ordered")
        cuda = SimpleNamespace(get_device_capability=lambda device: (12, 0))
        env = dict(
            self=graph,
            model_runner=runner,
            parallel=parallel,
            dsv41_sparse_index=index,
            ForwardMode=SimpleNamespace(TARGET_VERIFY="verify"),
            torch=SimpleNamespace(cuda=cuda),
        )
        self.assertTrue(eval(code, env))
        for obj, key, other in (
            (graph, "capture_forward_mode", "decode"),
            (graph, "captured_req_width", 4),
            (runner, "is_draft_worker", True),
            (runner.spec_algorithm, "is_dspark", lambda: False),
            (runner.model_config.hf_text_config, "model_type", "deepseek_v4"),
            (parallel, "attn_cp_size", 1),
            (parallel, "moe_ep_size", 8),
            (index, "MODE", "off"),
            (cuda, "get_device_capability", lambda device: (9, 0)),
        ):
            with self.subTest(key=key):
                previous = getattr(obj, key)
                setattr(obj, key, other)
                self.assertFalse(eval(code, env))
                setattr(obj, key, previous)

    def test_manifest(self):
        files = json.loads(MANIFEST.read_text())
        self.assertEqual(len(files), 60)
        self.assertIn(f"/{PACKAGE}/srt/layers/cp/cp_decode_attn_tp.py", files)
        for target, (step,) in files.items():
            self.assertTrue(target.startswith(tuple(f"/{PACKAGE}/{part}/" for part in ("srt", "kernels"))))
            self.assertEqual(digest(MANIFEST.parent / step["source"]), step["source_sha256"])
        with self.assertRaisesRegex(ValueError, "requires SGLang"):
            install(ROOT, MANIFEST, "unverified")

    @unittest.skipUnless(os.environ.get("METAINFER_DSV41_SOURCE_DIR"), "unpatched SGLang source required")
    def test_pinned_install(self):
        upstream = Path(os.environ["METAINFER_DSV41_SOURCE_DIR"])
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, (step,) in json.loads(MANIFEST.read_text()).items():
                if step["base_sha256"]:
                    target = root / name[1:]
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(upstream / Path(name).relative_to("/" + PACKAGE), target)
            first = install(root, MANIFEST, COMMIT)
            self.check_verify_graph(root / PACKAGE / "srt/model_executor/runner/decode_cuda_graph_runner.py")
            self.check_cp_scale_layout(root / PACKAGE / "srt/layers/moe/moe_runner/flashinfer_cutlass.py")
            self.check_prefill_admission(root / PACKAGE / "srt/managers/scheduler.py")
            self.assertEqual(first, install(root, MANIFEST, COMMIT))
            (root / PACKAGE / "srt/models/deepseek_v4.py").write_text("# modified")
            with self.assertRaisesRegex(ValueError, "incompatible runtime"):
                install(root, MANIFEST, COMMIT)

    def test_unified_configuration(self):
        _, profile = load(MODEL.name)
        candidate = unified_profile(profile)["roles"]["standalone"]
        self.assertEqual(candidate["options"]["--warmups"], ["single_token_health"])
        self.assertEqual(candidate["options"]["--schedule-policy"], ["lpm"])
        self.assertEqual(candidate["options"]["--mem-fraction-static"], ["0.70"])
        self.assertEqual(candidate["options"]["--swa-full-tokens-ratio"], ["0.020833333333333332"])
        self.assertEqual(profile["roles"]["standalone"]["options"]["--swa-full-tokens-ratio"], ["0.25"])
        self.assertEqual(candidate["options"]["--chunked-prefill-size"], ["32768"])
        self.assertEqual(candidate["options"]["--speculative-dspark-block-size"], ["5"])
        self.assertEqual(profile["roles"]["standalone"]["options"]["--speculative-dspark-block-size"], ["3"])
        self.assertEqual(candidate["env"]["METAINFER_DSV41_POLICY_COALESCE"], "0")
        self.assertFalse(any(key.startswith("DSK_") for key in candidate["env"]))

    def test_recipe_segment_cache(self):
        import runpy
        from unittest.mock import patch

        calls = []

        def encode(segments):
            calls.append(segments)
            return SimpleNamespace(ids=[int(special) for _, special in segments])

        with patch.dict(os.environ, METAINFER_DSV41_TOKEN_CACHE="on"):
            module = runpy.run_path(str(MANIFEST.parent / "dsv41_token_cache.py"))
        tok = SimpleNamespace(encode_segments=encode)
        request = SimpleNamespace(headers={"x-session-id": "a"})
        prefix = [("token", True)]
        suffix = [("token", False)]
        with module["session"](request):
            self.assertEqual(module["encode_segments"](tok, prefix), [1])
            self.assertEqual(module["encode_segments"](tok, prefix + suffix), [1, 0])
            self.assertEqual(calls[-1], suffix)
        request.headers["authorization"] = "other"
        with module["session"](request):
            self.assertEqual(module["encode_segments"](tok, prefix + suffix), [1, 0])
            self.assertEqual(calls[-1], prefix + suffix)
            module["flush"]()
            self.assertEqual(module["encode_segments"](tok, prefix + suffix), [1, 0])
            self.assertEqual(len(calls), 4)
