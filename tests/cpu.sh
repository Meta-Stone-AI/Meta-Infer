#!/usr/bin/env bash
# Entry point for CPU-only CI. No dependency downloads or Docker access.
set -euo pipefail
cd "$(dirname "$0")/.."
case "$#:$*" in
    0:|1:--full) ;;
    *) echo "usage: bash tests/cpu.sh [--full]" >&2; exit 2 ;;
esac

for file in tests/*.sh tests/gpu/*.sh tools/*.sh; do
    bash -n "$file"
done
command -v patch >/dev/null || { echo "Install patch first." >&2; exit 2; }

"${PYTHON:-python3}" -B - "$@" <<'PY'
import os
from pathlib import Path
import sys
import unittest

if sys.version_info < (3, 10):
    sys.exit("Python 3.10 or newer is required.")
full = "--full" in sys.argv
if full:
    required = ("METAINFER_GLM54_SOURCE_DIR", "METAINFER_DSV41_SOURCE_DIR", "METAINFER_FLASHINFER_SOURCE_DIR", "METAINFER_STEP5_PREVIEW_SOURCE_DIR",
                "METAINFER_FLASH_FP8_SOURCE_DIR", "METAINFER_FLASH_NVFP4_SOURCE_DIR")
    missing = [key for key in required if not os.getenv(key) or not Path(os.environ[key]).is_dir()]
    if missing:
        sys.exit("Missing source directories (see docs/getting-started/dependencies.md): " + ", ".join(missing))

suite = unittest.defaultTestLoader.discover("tests")
if not suite.countTestCases():
    sys.exit("No CPU tests discovered.")
result = unittest.TextTestRunner(verbosity=2).run(suite)
if full and result.skipped:
    sys.exit("Full replay requires every test to run.")
sys.exit(not result.wasSuccessful())
PY
