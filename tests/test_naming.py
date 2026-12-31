"""Offline checks for the generated environment reference and project-owned source names."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from metainfer.env_names import PROJECT_KEYS
from tools import check_naming as naming


class NamingTests(unittest.TestCase):
    def test_repository(self):
        naming.check()

    def test_registry_rejects_duplicates_and_malformed_names(self):
        for names in [
            ("METAINFER_A", "METAINFER_A"),
            ("OTHER_CUSTOM",),
            ("METAINFER__LOWER_case",),
            (1,),
        ]:
            with self.subTest(names=names), self.assertRaises(ValueError):
                naming.read_registry(f"PROJECT_KEYS = {names!r}")

    def test_profiles_reject_aliases_and_unknown_keys(self):
        for key in [
            "HY4_X",
            "STEP5_X",
            "MI_X",
            "QCOMM",
            "SGLANG_GLM53_NEW_FLAG",
            "SGLANG_GLM53_QPREP_DIRECT",
            "METAINFER_TYPO",
            "MixedCase",
        ]:
            profiles = {"test": {"roles": {"decode": {"env": {key: "1"}}}}}
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "test/decode"):
                naming.profile_values(profiles, PROJECT_KEYS)
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            json.loads('{"MI_ROLE": "a", "MI_ROLE": "b"}', object_pairs_hook=naming.unique_fields)

    def test_source_names(self):
        for path in [
            "kernels/kv_cache/packed_fp4.cu",
            "engine/sglang/__init__.py",
            "metainfer/_config.py",
        ]:
            naming.check_filename(Path(path))
        for path in [
            "kernels/attention/my_prefill.py",
            "models/step5/source/python/ops/v035_fused.py",
            "tests/bad-module.py",
            "patches/attention/BadKernel.py.patch",
            "mi_runtime/BadModule.py",
            "metainfer/clock-rate.py",
            "kernels/communication/pr72_collective.cuh",
        ]:
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "snake_case"):
                naming.check_filename(Path(path))

    def test_reference_tracks_values_and_registry(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for folder in ["metainfer", "models/test/profiles", "docs/reference"]:
                (root / folder).mkdir(parents=True)
            source = root / "metainfer/env_names.py"
            source.write_text('PROJECT_KEYS = ("METAINFER_MODEL",)')
            profile = root / "models/test/profiles/model_a.json"
            profile.write_text(
                json.dumps(
                    {
                        "roles": {
                            "prefill": {"env": {"NCCL_DEBUG": "INFO"}},
                            "decode": {"env": {"NCCL_DEBUG": "WARN", "SGLANG_STEP5_QUANTIZE_BF16_MOE": "1"}},
                        }
                    }
                )
            )
            naming.check(root, write=True)
            naming.check(root)
            reference = root / naming.REFERENCE
            original = reference.read_text()
            self.assertIn("`model_a/prefill` = `INFO`", original)
            self.assertIn("`model_a/decode` = `WARN`", original)
            self.assertIn("`METAINFER_MODEL` |", original)
            profile.write_text(profile.read_text().replace("WARN", "INFO"))
            with self.assertRaisesRegex(ValueError, "stale"):
                naming.check(root)
            self.assertEqual(reference.read_text(), original)
            naming.check(root, write=True)
            source.write_text(source.read_text().replace("MODEL", "OTHER"))
            with self.assertRaisesRegex(ValueError, "stale"):
                naming.check(root)
