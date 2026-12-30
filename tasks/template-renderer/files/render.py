"""Starter script (buggy) for rendering {{key}} templates safely."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 3:
        return 1
    tmpl = Path(sys.argv[1]).read_text(encoding="utf-8")
    ctx = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    for k, v in ctx.items():
        tmpl = tmpl.replace(f"{{{{{k}}}}}", str(v))
    print(tmpl, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
