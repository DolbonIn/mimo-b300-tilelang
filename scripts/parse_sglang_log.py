#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ACCEPT_PATTERNS = [
    re.compile(r"accept(?:ance)?[_ -]?length[^0-9]*(?P<value>[0-9]+(?:\.[0-9]+)?)", re.I),
    re.compile(r"avg[_ -]?accept[^0-9]*(?P<value>[0-9]+(?:\.[0-9]+)?)", re.I),
]
TPS_PATTERNS = [
    re.compile(r"(?P<value>[0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s|tps)", re.I),
]


def extract(path: Path) -> dict[str, list[float]]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    out = {"accept_length": [], "tps": []}
    for pattern in ACCEPT_PATTERNS:
        out["accept_length"].extend(float(m.group("value")) for m in pattern.finditer(text))
    for pattern in TPS_PATTERNS:
        out["tps"].extend(float(m.group("value")) for m in pattern.finditer(text))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract acceptance/TPS-like metrics from SGLang logs")
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.log), indent=2))


if __name__ == "__main__":
    main()
