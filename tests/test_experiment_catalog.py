from __future__ import annotations

from mimo_b300_tilelang.experiments.catalog import get_experiment, list_experiments


def test_catalog_contains_core_experiments() -> None:
    ids = {row["id"] for row in list_experiments()}
    assert "M0_ACCEPT_SGLANG_BASELINE" in ids
    assert "M1_TILELANG_MOE_GEMM_SWEEP" in ids
    assert "M4_JITTER_1MS_NSYS" in ids


def test_get_experiment_has_decision_rule() -> None:
    exp = get_experiment("M1_MXFP4_DEQUANT_BITEXACT")
    assert "decision_rule" in exp
    assert exp["scenario_matrix"]["block_size"] == [32]
