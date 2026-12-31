"""Validate the TP4 NVFP4 reconstruction chain without executing model code."""

import ast
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

from tools.flash_fp8 import COMMIT, install as install_fp8
from tools.flash_nvfp4 import install
from tools.glmflash_check import audit
from tools.prepare import digest

ROOT = Path(__file__).resolve().parents[1]
PACK = ROOT / "models/glm53_flash/nvfp4"
SOURCE = ROOT / "models/glm53_flash/optimizations"
PREFIX = "/sgl-workspace/sglang/python/sglang/"
INHERITED = json.loads((PACK / "manifest.json").read_text())
RELEASE = json.loads((SOURCE / "glm53-flash-nvfp4.json").read_text())


class FlashNVFP4(unittest.TestCase):
    def check_mhc_writes(self, root):
        # TileLang's race checker must see the loop variable in each output
        # subscript and its tail guard to distinguish rows within a block.
        tree = ast.parse((root / PREFIX[1:] / "kernels/ops/layernorm/mhc.py").read_text())
        (kernel,) = [
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "mhc_pre_gemm_sqrsum_splitk_stage_0"
        ]
        writes = {
            ast.unparse(node.targets[0])
            for guard in ast.walk(kernel)
            if isinstance(guard, ast.If) and ast.unparse(guard.test) == "px * token_block + i < num_tokens"
            for node in guard.body
            if isinstance(node, ast.Assign)
        }
        self.assertEqual(
            writes,
            {"sqrsum_partial[bz, px * token_block + i]", "out_partial[bz, px * token_block + i, j]"},
        )

    def check_dsa_reduction(self, root):
        # With TP == CP, ATTN_TP is one rank. The DSA output projection must
        # override the upstream deferral default unless the boundary sums TP.
        tree = ast.parse((root / PREFIX[1:] / "srt/models/glm5_next.py").read_text())
        (layer,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Glm5NextDecoderLayer"]
        methods = {n.name: n for n in layer.body if isinstance(n, ast.FunctionDef)}
        (branch,) = [
            n
            for n in methods["__init__"].body
            if isinstance(n, ast.If) and isinstance(n.test, ast.Attribute) and n.test.attr == "is_linear_attn"
        ]
        inline = [
            n.value
            for n in branch.orelse
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Attribute)
            and t.attr == "defer_cp_decode_attn_tp"
            and isinstance(t.value, ast.Attribute)
            and t.value.attr == "self_attn"
        ]
        self.assertEqual(len(inline), 1, "DSA decode must own the TP sum")
        self.assertIs(ast.literal_eval(inline[0]), False)
        (declaration,) = [
            n
            for n in ast.walk(methods["stage_facts"])
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "declare_attn"
        ]
        self.assertNotIn(
            "ordinary_tp_group",
            {kw.arg for kw in declaration.keywords},
            "An inline TP sum must not also be deferred to the boundary",
        )

    def test_dependency_chain(self):
        self.assertEqual(len(INHERITED), 13)
        self.assertEqual(len(INHERITED | RELEASE), 41)
        for path, steps in INHERITED.items():
            self.assertTrue(path.startswith((PREFIX, "/opt/meta-infer/glm_flash/")))
            self.assertEqual(len(steps), 1)
            step = steps[0]
            self.assertEqual(digest(PACK / step["source"]), step["source_sha256"])
            if path in RELEASE:
                self.assertEqual(step["output_sha256"], RELEASE[path][0]["base_sha256"])

    def test_collective_profile(self):
        profile = json.loads((PACK.parent / "profiles/glm53-flash-nvfp4.json").read_text())
        role = profile["roles"]["standalone"]
        self.assertEqual(role["gpus"], 4)
        self.assertEqual(role["options"]["--max-running-requests"], ["48"])
        self.assertEqual(role["env"]["METAINFER_GLM_FLASH_NVFP4_COMM_MODE"], "dynamic")
        base = "/opt/meta-infer/glm_flash/sm12x/"
        config = SOURCE / RELEASE[base + "pcie_complete_configs.json"][-1]["source"]
        self.assertEqual(
            json.loads(config.read_text())["max_numel"], int(role["env"]["SGLANG_PCIE_IPC_MAX_NUMEL"])
        )
        for filename in ("nvfp4_collectives.cu", "owner.cu", "vocab.cu", "wire.cuh", "build.sh"):
            item = RELEASE[base + "nvfp4_collectives/" + filename][0]
            self.assertEqual(digest(SOURCE / item["source"]), item["source_sha256"])

    def test_wrong_fp8_input(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            hook = root / "opt/meta-infer/glm_flash/kda_owner_hook.py"
            hook.parent.mkdir(parents=True)
            hook.write_text("unexpected")
            with self.assertRaisesRegex(ValueError, "incorrect FP8 input"):
                install(root, SOURCE, PACK)
            self.assertFalse((root / "opt/meta-infer/glm_flash/reduced_greedy_head.py").exists())

    @unittest.skipUnless(os.getenv("METAINFER_FLASH_NVFP4_SOURCE_DIR"), "requires SGLang 1.0.0 tree")
    def test_replay(self):
        upstream = Path(os.environ["METAINFER_FLASH_NVFP4_SOURCE_DIR"])
        fp8 = PACK.parent / "fp8"
        needed = set(json.loads((fp8 / "original.json").read_text()))
        for manifest in (json.loads((fp8 / "manifest.json").read_text()), INHERITED, RELEASE):
            needed.update(
                path
                for path, steps in manifest.items()
                if path.startswith(PREFIX) and steps[0]["base_sha256"]
            )
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in needed:
                target = root / name[1:]
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(upstream / name.removeprefix(PREFIX), target)
            install_fp8(root, SOURCE, fp8, COMMIT)
            with self.subTest(profile="FP8 TP8"):
                self.check_dsa_reduction(root)
                self.check_mhc_writes(root)
            self.assertEqual(install(root, SOURCE, PACK)["targets"], 41)
            with self.subTest(profile="NVFP4 TP4"):
                self.check_dsa_reduction(root)
                self.check_mhc_writes(root)
            for path, steps in (INHERITED | RELEASE).items():
                self.assertEqual(digest(root / path[1:]), steps[-1]["output_sha256"])
            report = audit("glm53-flash-nvfp4", SOURCE, root=root, verify=True)
            self.assertEqual(report["blockers"], 0)
