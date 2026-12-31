"""CPU-only portable operator checks; never executes or emulates the GPU math."""

import ast
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "kernels/quantization" / "silu_fp8.py"


class PortableTest(unittest.TestCase):
    def test_no_engine_import(self):
        for p in SOURCE.parent.glob("*.py"):
            for node in ast.walk(ast.parse(p.read_text())):
                if isinstance(node, ast.Import):
                    names = [n.name for n in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [node.module or ""]
                else:
                    continue
                for name in names:
                    self.assertNotIn(name.partition(".")[0], {"sglang", "vllm", "metainfer"})

    def test_entry_points(self):
        # Resolve the names in a fresh interpreter without site-packages or GPU libraries.
        subprocess.run(
            [
                sys.executable,
                "-ISB",
                "-c",
                """
from pathlib import Path
import sys
from types import ModuleType

base = Path.cwd() / "kernels"
sys.path[:0] = [str(base.parent), str(base)]
sys.modules['torch'] = ModuleType('torch')
triton = sys.modules['triton'] = ModuleType('triton')
triton.jit = lambda f: f
triton.language = sys.modules['triton.language'] = ModuleType('triton.language')
triton.language.constexpr = object()
from quantization.silu_fp8 import silu_and_mul_quantize_fp8
assert callable(silu_and_mul_quantize_fp8)
assert 'sglang' not in sys.modules
""",
            ],
            cwd=ROOT,
            check=True,
        )


if __name__ == "__main__":
    unittest.main()
