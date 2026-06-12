from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .ledger import read_records


def summarize_records(records: list[dict[str, Any]]) -> str:
    lines = ["# MiMo B300 TileLang experiment summary", ""]
    if not records:
        lines.append("No records found.")
        return "\n".join(lines) + "\n"

    by_exp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_exp[rec.get("experiment_id", "UNKNOWN")].append(rec)

    lines.append(f"Total runs: {len(records)}")
    lines.append("")
    for exp_id in sorted(by_exp):
        rows = by_exp[exp_id]
        status_counts = Counter(r.get("status", "unknown") for r in rows)
        latest = rows[-1]
        lines.append(f"## {exp_id}")
        lines.append("")
        lines.append("Statuses: " + ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items())))
        lines.append(f"Latest run: `{latest.get('run_id')}` at {latest.get('timestamp_utc')}")
        if latest.get("decision"):
            lines.append(f"Decision: **{latest['decision']}**")
        if latest.get("metrics"):
            lines.append("Latest metrics:")
            for key, value in sorted(latest["metrics"].items()):
                lines.append(f"- `{key}`: {value}")
        if latest.get("notes"):
            lines.append(f"Notes: {latest['notes']}")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment ledger")
    parser.add_argument("--ledger", default="runs/ledger.jsonl")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    summary = summarize_records(read_records(args.ledger))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(summary, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(summary)


if __name__ == "__main__":
    main()
