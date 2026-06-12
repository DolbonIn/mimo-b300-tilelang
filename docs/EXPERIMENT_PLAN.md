# Experiment and implementation plan

이 프로젝트의 실험은 “한 번 측정하고 끝”이 아니라, 실험 point를 명시하고 결과를 append-only ledger에 쌓아 다음 구현 결정을 내리는 구조다.

## 원칙

1. **Correctness before speed**: MXFP4, route/topk, attention, DFlash acceptance가 맞지 않으면 TPS 개선은 무효다.
2. **Reference first**: SGLang + FlashInfer + FA4를 reference로 둔다.
3. **Microbenchmark → fused op → runtime scheduling** 순서로만 승격한다.
4. **1ms bucket jitter gate**: 평균 TPS가 좋아져도 p95/p99 jitter가 나빠지면 reject한다.
5. **Append-only results**: 모든 run은 `runs/ledger.jsonl`에 쌓고, raw artifact는 run_id 디렉터리에 저장한다.

## 단계별 작업

### M0. SGLang / DFlash semantic reproduction

#### Task M0.1: SGLang baseline acceptance

- 구현: `scripts/make_sglang_command.py`, `scripts/parse_sglang_log.py`
- 실행:

```bash
python scripts/make_sglang_command.py --model-path XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash --tp 4 --ep 4 --attention-backend fa4 --moe-runner-backend flashinfer_mxfp4 --dflash
python scripts/run_experiment.py --id M0_ACCEPT_SGLANG_BASELINE --command "<server+client harness>"
```

- 실험 지점:
  - `fa4` vs `fa3` vs `flashinfer`
  - page size 1/16/128
  - TP4/EP4 vs TP4 only
  - coding/math/agent/general prompt set
- 결과 판단:
  - greedy exactness pass
  - coding accept length >= 5.0이면 TileLang kernel 단계로 승격
  - accept length 1-2대면 M0.2로 이동

#### Task M0.2: DFlash artifact variant sweep

- 구현 예정 위치: `src/mimo_b300_tilelang/dflash_debug/`
- 실험 지점:
  - hidden capture layer set
  - `mask_embedding.pt` sidecar vs state_dict load
  - position id offset -1/0/+1
  - compact window cache location absolute/relative
  - attention sink 0/4/8/16
- 기록:
  - hidden cosine by captured layer
  - draft logits diff
  - target logits diff
  - first reject position histogram
- 결과 판단:
  - acceptance가 회복되는 variant를 `configs/dflash_semantic_lock.json`로 저장

### M1. MXFP4 / MoE kernel correctness and performance

#### Task M1.1: MXFP4 dequant bit-exactness

- 구현: `src/mimo_b300_tilelang/mxfp4.py`
- 테스트: `pytest tests/test_mxfp4.py`
- 실험 지점:
  - random tensor
  - boundary values around E2M1 thresholds
  - all-zero blocks
  - scale extremes
  - MiMo loaded weight shard sample
- 결과 판단:
  - packed/scale equality for synthetic quantization
  - dequant max abs diff under bf16 tolerance

#### Task M1.2: TileLang MXFP4 expert GEMM sweep

- 구현: `src/mimo_b300_tilelang/kernels/tilelang_mxfp4_expert_gemm.py`
- reference: SGLang `flashinfer_mxfp4` fused path
- 실험 지점:
  - `block_M`: 1/2/4/8/16
  - `block_N`: 64/128/256
  - `block_K`: 64/128/256
  - `num_stages`: 3/4/5
  - `threads`: 128/256/384
  - route distribution: single hot, uniform, zipf, live captured
- Nsight Compute metrics:
  - `dram__throughput.avg.pct_of_peak_sustained_elapsed`
  - `sm__throughput.avg.pct_of_peak_sustained_elapsed`
  - `smsp__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active`
  - `smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct`
  - shared-memory replay/bank conflict metrics
- 결과 판단:
  - output diff pass
  - p50 kernel time >= FlashInfer or p95 jitter lower
  - Pareto frontier만 `reports/autotune_moe.csv`에 남김

#### Task M1.3: Route/topk/permute stress

- 구현 예정: `src/mimo_b300_tilelang/kernels/route_permute.py`
- 실험 지점:
  - top-8 exactness
  - expert hot-spot
  - atomic append vs prefix-sum vs persistent queue
  - combine cost
- 결과 판단:
  - route+permute+combine p95 < MoE GEMM p95의 10%

### M2. Attention and small-op fusion

#### Task M2.1: SWA window=128 TileLang attention

- 구현 예정: `src/mimo_b300_tilelang/kernels/swa_decode_tilelang.py`
- 실험 지점:
  - split-KV 1/2/4/8
  - page size 1/16/128
  - batch tokens 1/2/4/8/16
  - long-context positions 4K/64K/1M
- 결과 판단:
  - SWA layer output diff pass
  - p95 <= FA4/FlashInfer reference

#### Task M2.2: RMSNorm + QKV + RoPE + KV write fusion

- 구현 예정: `src/mimo_b300_tilelang/kernels/fused_small_ops.py`
- 실험 지점:
  - rms only
  - rms+qkv
  - rms+qkv+rope
  - rms+qkv+rope+kvwrite
  - full with SWA
- 결과 판단:
  - launch count 감소
  - host gap 감소
  - register pressure/occupancy 손실이 p95를 악화시키지 않을 것

### M3. Persistent runtime / CUDA Graph

#### Task M3.1: CUDA Graph capture

- 구현 예정: `src/mimo_b300_tilelang/runtime/cuda_graph.py`
- 실험 지점:
  - eager vs graph
  - static shape padding policy
  - request admission batching
- 결과 판단:
  - steady-state host launch gap 제거

#### Task M3.2: Persistent engine prototype

- 구현 skeleton: `csrc/persistent_engine.cu`
- 실험 지점:
  - device queue polling overhead
  - warp group split
  - per-rank persistent worker count
  - communication worker overlap
- 결과 판단:
  - GPU idle p95 < 5%
  - p95 cycle jitter < 20%

### M4. 4×B300 full-system experiments

#### Task M4.1: TP4/EP4 placement

- 실험 지점:
  - contiguous 96 experts/GPU
  - hash-balanced placement
  - live hot-expert rebalance
  - logical EP32 colocated on 4 GPUs
- 결과 판단:
  - rank별 idle 균형
  - exposed NCCL <= cycle budget 10%

#### Task M4.2: 1ms bucket Nsight regression gate

- 구현 예정: `scripts/nsys_sqlite_to_buckets.py`
- 실험 지점:
  - baseline vs tilelang_moe vs persistent vs full
  - 1ms bucket busy pct
  - gap count and p95 gap
- 결과 판단:
  - TPS가 증가해도 p99 jitter가 20% 이상 악화되면 reject

## 결과 저장 형식

각 run은 다음과 같이 append된다.

```json
{
  "run_id": "20260612T120000Z-M1_TILELANG_MOE_GEMM_SWEEP-a1b2c3",
  "experiment_id": "M1_TILELANG_MOE_GEMM_SWEEP",
  "git_sha": "...",
  "command": "...",
  "params": {"block_M": 8, "block_N": 128, "block_K": 128},
  "metrics": {"kernel_us": 37.2, "output_max_abs_diff": 0.001},
  "artifacts": ["runs/artifacts/.../ncu.ncu-rep"],
  "decision": "promote"
}
```

요약은 다음으로 생성한다.

```bash
python scripts/summarize_results.py --ledger runs/ledger.jsonl --out reports/summary.md
```
