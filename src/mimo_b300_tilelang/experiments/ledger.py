from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .catalog import get_experiment


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def current_git_sha(root: str | Path = ".") -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], cwd=root, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def make_run_id(experiment_id: str, command: str | None = None) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    digest = hashlib.sha1(f"{experiment_id}:{command}:{ts}:{os.getpid()}".encode()).hexdigest()[:8]
    return f"{ts}-{experiment_id}-{digest}"


@dataclass
class RunRecord:
    schema_version: str
    run_id: str
    timestamp_utc: str
    experiment_id: str
    status: str
    git_sha: str | None = None
    command: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    artifacts: list[str] = field(default_factory=list)
    decision: str | None = None
    notes: str | None = None


def append_record(record: RunRecord, ledger_path: str | Path) -> None:
    p = Path(ledger_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record), ensure_ascii=False, sort_keys=True) + "\n")


def read_records(ledger_path: str | Path) -> list[dict[str, Any]]:
    p = Path(ledger_path)
    if not p.exists():
        return []
    records: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {p}:{line_no}: {exc}") from exc
    return records


def record_planned_run(experiment_id: str, ledger: str | Path, command: str | None, notes: str | None) -> RunRecord:
    exp = get_experiment(experiment_id)
    record = RunRecord(
        schema_version="1.0",
        run_id=make_run_id(experiment_id, command),
        timestamp_utc=utc_now(),
        experiment_id=experiment_id,
        status="planned",
        git_sha=current_git_sha(Path(__file__).resolve().parents[3]),
        command=command or f"DRY_RUN: {exp.get('implementation_hook', '')}",
        params={"scenario_matrix": exp.get("scenario_matrix", {})},
        metrics={},
        artifacts=[],
        decision="pending",
        notes=notes,
    )
    append_record(record, ledger)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Append a planned run to the experiment ledger")
    parser.add_argument("--id", required=True, help="Experiment id")
    parser.add_argument("--ledger", default="runs/ledger.jsonl")
    parser.add_argument("--command", default=None)
    parser.add_argument("--notes", default=None)
    args = parser.parse_args()
    record = record_planned_run(args.id, args.ledger, args.command, args.notes)
    print(json.dumps(asdict(record), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
