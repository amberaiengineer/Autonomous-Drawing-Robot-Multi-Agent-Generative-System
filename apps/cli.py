#!/usr/bin/env python3
"""Launch the cocreator CLI from repo root (`brushstroke_actor/`).

Run: `python apps/cli.py ...` or `uv run python apps/cli.py ...`
The real implementation lives under `brushstroke-cocreator/apps/cli.py`.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    project = root / "brushstroke-cocreator"
    target = project / "apps" / "cli.py"
    if not target.is_file():
        print(f"Missing CLI script: {target}", file=sys.stderr)
        sys.exit(1)
    os.chdir(project)
    argv = [sys.executable, str(target), *sys.argv[1:]]
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
