"""The browser gives the same answers as Python. Run with: pytest -m browser"""

import shutil
import subprocess

import pytest

from conftest import ROOT

pytestmark = pytest.mark.browser


def test_firefox_agrees_with_python_and_refuses_damaged_bundles(finished):
    if not (shutil.which("node") and shutil.which("firefox")):
        pytest.skip("needs node and firefox")
    if not (ROOT / "browser/node_modules/onnxruntime-web").exists():
        pytest.skip("run: npm ci --prefix browser")
    r = subprocess.run(
        ["node", str(ROOT / "browser/check.mjs"), str(finished.bundle)], capture_output=True, text=True, timeout=180
    )
    assert r.returncode == 0, r.stdout + r.stderr
