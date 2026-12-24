"""onnxruntime (through markitdown) must not report its use to Microsoft."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PARSE = """
import sys
sys.path.insert(0, sys.argv[1])
import server, router
result = router.route(b"<h1>Hello</h1><p>A short page.</p>", filename="page.html")
print("onnxruntime" in sys.modules, "Hello" in result.final.markdown)
"""


def test_parsing_never_sets_up_the_library_usage_reports(tmp_path):
    # The library keeps a device id and a queue on disk as soon as reporting is on. It
    # is silent by itself where CI is set, so this runs the server's own code in a
    # process that looks like a person's computer.
    skip = {"CI", "GITHUB_ACTIONS", "ORT_DISABLE_TELEMETRY"}
    env = {k: v for k, v in os.environ.items() if k not in skip}
    env |= {"HOME": str(tmp_path), "XDG_CACHE_HOME": str(tmp_path / "cache")}
    done = subprocess.run(
        [sys.executable, "-c", PARSE, str(ROOT)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120,
    )
    assert done.stdout.split() == ["True", "True"], done.stderr
    assert [p for p in tmp_path.rglob("*") if ".onnxruntime" in p.parts and p.is_file()] == []
