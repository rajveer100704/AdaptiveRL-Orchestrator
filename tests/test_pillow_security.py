"""Regression test for CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9) in the installed Pillow.

Pillow <= 13.0.0 crashes the process with SIGFPE when ImageMath divides or takes the modulo of
INT32_MIN by -1 on mode-"I" images. The project pins Pillow to the upstream fix commit
(python-pillow/Pillow#10641; see pyproject.toml and docs/security.md). The edge case runs in a
child process so that a crash fails this test instead of killing the test runner.
"""

from __future__ import annotations

import subprocess
import sys

import PIL
from packaging.version import Version

_SNIPPET = """
from PIL import Image, ImageMath

m = Image.new("I", (1, 1), -(2**31))  # INT32_MIN
n = Image.new("I", (1, 1), -1)
div = ImageMath.lambda_eval(lambda a: a["M"] / a["N"], M=m, N=n)
mod = ImageMath.lambda_eval(lambda a: a["M"] % a["N"], M=m, N=n)
print(div.mode, div.getpixel((0, 0)), mod.mode, mod.getpixel((0, 0)))
"""


def test_installed_pillow_contains_imagemath_fix() -> None:
    # Every release up to and including 13.0.0 is affected; the pinned fix commit reports 13.1.0.dev0.
    assert Version(PIL.__version__) >= Version("13.1.0.dev0"), PIL.__version__


def test_imagemath_int32_min_divided_by_minus_one_does_not_crash() -> None:
    result = subprocess.run(  # noqa: S603 - fixed snippet, current interpreter
        [sys.executable, "-c", _SNIPPET], capture_output=True, text=True, timeout=60, check=False
    )
    assert result.returncode == 0, f"returncode={result.returncode} stderr={result.stderr!r}"
    # Same expectations as upstream Tests/test_imagemath_lambda_eval.py::test_binary_int32_min.
    assert result.stdout.split() == ["I", "-2147483648", "I", "0"]
