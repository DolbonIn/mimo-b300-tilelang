from __future__ import annotations

from pathlib import Path

from mimo_b300_tilelang.experiments.ledger import read_records, record_planned_run


def test_record_planned_run(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.jsonl"
    rec = record_planned_run("M0_ACCEPT_SGLANG_BASELINE", ledger, command=None, notes="unit test")
    records = read_records(ledger)
    assert len(records) == 1
    assert records[0]["run_id"] == rec.run_id
    assert records[0]["status"] == "planned"
    assert records[0]["decision"] == "pending"
