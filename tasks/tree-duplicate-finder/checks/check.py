"""Hidden grader check for tree-duplicate-finder (verifies output + hidden tree)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

EXPECTED_MAIN = [
    ["a/one.txt", "b/copy_one.txt"],
    ["c/nested/copy_two.txt", "c/two.txt"],
]


def main() -> int:
    main_out = Path("/workspace/dupes.json")
    if not main_out.is_file():
        sys.stderr.write("Missing /workspace/dupes.json\n")
        return 1
    actual_main = json.loads(main_out.read_text(encoding="utf-8"))
    if actual_main != EXPECTED_MAIN:
        sys.stderr.write(f"Expected {EXPECTED_MAIN}, got {actual_main}\n")
        return 1

    # Also test against a hidden synthetic tree in /tmp via subprocess.
    synth = Path("/tmp/hidden_tree")
    (synth / "x").mkdir(parents=True, exist_ok=True)
    (synth / "y").mkdir(parents=True, exist_ok=True)
    (synth / "x" / "p.bin").write_bytes(b"\x00\x01\x02")
    (synth / "y" / "q.bin").write_bytes(b"\x00\x01\x02")
    (synth / "y" / "r.bin").write_bytes(b"\x09")
    synth_out = Path("/tmp/synth_dupes.json")

    proc = subprocess.run(
        [sys.executable, "-I", "/workspace/find_dupes.py", str(synth), str(synth_out)],
        cwd="/workspace",
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )
    if proc.returncode != 0:
        sys.stderr.write(f"find_dupes.py failed on synthetic tree: {proc.stderr}\n")
        return 1
    actual_synth = json.loads(synth_out.read_text(encoding="utf-8"))
    if actual_synth != [["x/p.bin", "y/q.bin"]]:
        sys.stderr.write(f"Synthetic mismatch: {actual_synth}\n")
        return 1

    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
