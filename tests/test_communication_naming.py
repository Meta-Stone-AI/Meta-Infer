"""Exercise INT8 extension names and dispatch on CPU without importing CUDA."""

from importlib import import_module
import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


class CommunicationNamingTest(unittest.TestCase):
    def setUp(self):
        torch = SimpleNamespace(Tensor=object, empty_like=Mock(return_value=object()))
        modules = patch.dict(sys.modules, {"torch": torch})
        modules.start()
        self.addCleanup(modules.stop)
        self.ar = import_module("kernels.communication.int8_all_reduce")

    def test_loader_reuses_prebuilt_extension(self):
        ext = SimpleNamespace(buffer_bytes=lambda n: n, __file__="prebuilt.so")
        sys.modules["_metainfer_int8_all_reduce"] = ext
        with patch.object(self.ar, "_build_ext", side_effect=AssertionError("unexpected JIT")):
            self.assertIs(self.ar._load_ext(), ext)

    def test_default_dispatch_uses_group_128_for_both_output_forms(self):
        op = object.__new__(self.ar.Int8AllReduce)
        op.bases, op.rank, op.maxn = object(), 0, 8192
        inp = SimpleNamespace(numel=lambda: 512)
        with patch.dict(os.environ, {}, clear=True):
            kernel = Mock()
            op.ext = SimpleNamespace(all_reduce_int8=Mock(), all_reduce_int8_g128=kernel)
            out = op.run(inp)
            kernel.assert_called_once_with(op.bases, inp, out, 0, 512, 8192, 3)
            kernel.reset_mock()
            op.run_into(inp, out)
            kernel.assert_called_once_with(op.bases, inp, out, 0, 512, 8192, 3)
            op.ext.all_reduce_int8.assert_not_called()

    def test_known_variant_never_silently_selects_another_group(self):
        ext = SimpleNamespace(all_reduce_int8=object())
        self.assertIs(self.ar._resolve_variant(ext, "g16"), ext.all_reduce_int8)
        with self.assertRaises(AttributeError):
            self.ar._resolve_variant(ext, "g128")

    def test_only_the_project_namespace_is_registered(self):
        source = Path(self.ar.__file__).with_suffix(".cu").read_text()
        namespaces = re.findall(r"TORCH_LIBRARY(?:_FRAGMENT|_IMPL)?\((\w+),", source)
        self.assertEqual(set(namespaces), {"metainfer"})
        self.assertNotIn("m.attr(", source)
        self.assertIn('m.def("all_reduce_int8_no_scale_benchmark",', source)

    def test_production_variants_have_dispatcher_and_pybind_entries(self):
        source = Path(self.ar.__file__).with_suffix(".cu").read_text()
        for variant in ("g16", "g32", "g64", "g128", "b", "bp"):
            name = self.ar._VARIANTS[variant]
            with self.subTest(variant=variant):
                self.assertIn(f'm.impl("{name}", &metainfer::{name})', source)
                self.assertIn(f'm.def("{name}", &metainfer::{name},', source)
        self.assertNotIn('m.impl("all_reduce_int8_no_scale_benchmark"', source)
