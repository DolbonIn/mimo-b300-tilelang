#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
from pathlib import Path


def run(cmd: list[str]) -> str | None:
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=20).strip()
    except Exception as exc:
        return f"ERROR: {exc}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="runs/env.json")
    args = parser.parse_args()
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nvidia_smi": run(["nvidia-smi"]),
        "nvcc": run(["nvcc", "--version"]),
        "nsys": run(["nsys", "--version"]),
        "ncu": run(["ncu", "--version"]),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
