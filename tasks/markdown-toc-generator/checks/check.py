"""Hidden grader check for markdown-toc-generator (synthetic subprocess test)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SYNTHETIC_MD = "# Alpha Guide\n```python\n## Fake Heading\n```\n## Beta & Gamma!\n### Deep Dive\n"
EXPECTED = (
    "- [Alpha Guide](#alpha-guide)\n  - [Beta & Gamma!](#beta-gamma)\n    - [Deep Dive](#deep-dive)"
)


def main() -> int:
    tmp_md = Path("/tmp/hidden_doc.md")
    tmp_md.write_text(SYNTHETIC_MD, encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-I", "/workspace/toc.py", str(tmp_md)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"toc.py failed: {proc.stderr}\n")
        return 1
    if proc.stdout.strip() != EXPECTED:
        sys.stderr.write(f"Expected:\n{EXPECTED}\nGot:\n{proc.stdout.strip()}\n")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
