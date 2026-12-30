"""Hidden grader check for template-renderer (HTML escaping + missing key exit code 2)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def main() -> int:
    tmpl = Path("/tmp/hidden.tmpl")
    ctx = Path("/tmp/hidden_ctx.json")
    tmpl.write_text('<div title="{{title}}">{{body}}</div>\n', encoding="utf-8")
    ctx.write_text(json.dumps({"title": 'A "quoted" <tag>', "body": "x & y"}), encoding="utf-8")

    ok = subprocess.run(
        [sys.executable, "-I", "/workspace/render.py", str(tmpl), str(ctx)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    expected = '<div title="A &quot;quoted&quot; &lt;tag&gt;">x &amp; y</div>'
    if ok.returncode != 0 or ok.stdout.strip() != expected:
        sys.stderr.write(f"Escape check failed: rc={ok.returncode} out={ok.stdout!r}\n")
        return 1

    # Missing key must exit with code 2.
    ctx_missing = Path("/tmp/hidden_missing.json")
    ctx_missing.write_text(json.dumps({"title": "only title"}), encoding="utf-8")
    miss = subprocess.run(
        [sys.executable, "-I", "/workspace/render.py", str(tmpl), str(ctx_missing)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if miss.returncode != 2:
        sys.stderr.write(f"Expected exit code 2 for missing key, got {miss.returncode}\n")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
