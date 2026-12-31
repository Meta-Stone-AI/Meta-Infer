"""Warm up selection kernels before creating the prefill workers."""

import os
from pathlib import Path
import subprocess

from metainfer.env import getenv


def precompile(plan, env):
    env.pop("METAINFER_KV_ROW_BYTES", None)
    if (
        plan["role"] != "prefill"
        or getenv("METAINFER_STEP5_ENABLE_SELECTION_PRECOMPILE", "1", source=env) != "1"
    ):
        return
    child = env.copy()
    assembler = "/usr/local/cuda/bin/ptxas"
    if os.access(assembler, os.X_OK):
        child.setdefault("TRITON_PTXAS_BLACKWELL_PATH", assembler)
    # A separate process releases the CUDA context before SGLang starts.
    script = Path(__file__).with_name("warm_selection.py")
    subprocess.run([plan["argv"][0], "-Bu", str(script)], env=child, check=True)
