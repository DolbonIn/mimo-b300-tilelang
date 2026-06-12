#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


import argparse
import json
import shlex
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from mimo_b300_tilelang.experiments.ledger import RunRecord, append_record, current_git_sha, make_run_id, record_planned_run, utc_now


def parse_kv(items: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise ValueError(f"Expected key=value, got {item}")
        k, v = item.split("=", 1)
        out[k] = v
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run or record a MiMo B300 experiment")
    parser.add_argument("--id", required=True, help="Experiment id")
    parser.add_argument("--ledger", default="runs/ledger.jsonl")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--command", default=None, help="Command to execute")
    parser.add_argument("--set", dest="sets", action="append", default=[], help="Record param key=value")
    parser.add_argument("--notes", default=None)
    args = parser.parse_args()

    if args.dry_run:
        record = record_planned_run(args.id, args.ledger, args.command, args.notes)
        print(json.dumps(asdict(record), indent=2, ensure_ascii=False))
        return

    if not args.command:
        print("--command is required unless --dry-run is used", file=sys.stderr)
        sys.exit(2)

    run_id = make_run_id(args.id, args.command)
    artifact_dir = Path("runs") / "artifacts" / run_id
    artifact_dir.mkdir(parents=True, exist_ok=True)
    log_path = artifact_dir / "command.log"

    record = RunRecord(
        schema_version="1.0",
        run_id=run_id,
        timestamp_utc=utc_now(),
        experiment_id=args.id,
        status="running",
        git_sha=current_git_sha(Path(__file__).resolve().parents[1]),
        command=args.command,
        params=parse_kv(args.sets),
        artifacts=[str(log_path)],
        decision="pending",
        notes=args.notes,
    )
    append_record(record, args.ledger)

    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.run(shlex.split(args.command), stdout=log, stderr=subprocess.STDOUT, text=True)

    record.status = "pass" if proc.returncode == 0 else "fail"
    record.timestamp_utc = utc_now()
    record.metrics = {"returncode": proc.returncode}
    record.decision = "review"
    append_record(record, args.ledger)
    print(json.dumps(asdict(record), indent=2, ensure_ascii=False))
    sys.exit(proc.returncode)


if __name__ == "__main__":
    main()
