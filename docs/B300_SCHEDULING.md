# B300 scheduling and warp plan

## Hardware assumptions

Target node: 4×NVIDIA B300.

Per GPU planning constants:

- 160 SM
- 288GB HBM3E
- up to 8TB/s HBM bandwidth
- 4 fifth-generation Tensor Cores per SM
- 256KB tensor memory / SM-level locality features
- NVLink-class multi-GPU fabric

4 GPUs therefore expose approximately:

- 640 SM
- 1.152TB HBM capacity
- 32TB/s aggregate HBM bandwidth

## Decode cycle budget

Target accepted TPS: 2k–3k.

With DFlash block size 8:

- if acceptance length = 6, 2k TPS requires one verify cycle around 3ms
- if acceptance length = 6, 3k TPS requires one verify cycle around 2ms
- if acceptance length = 1.5, even a 2ms cycle is only 750 accepted TPS

Therefore the first gate is acceptance, not GEMM.

## SM budget draft

| SM pool | Initial allocation | Purpose |
|---|---:|---|
| MoE expert GEMM workers | 70–80% | MXFP4 W4A16 expert GEMM1/GEMM2 |
| Attention/SWA workers | 10–15% | SWA=128, global attention reference backend |
| DFlash/logits/accept workers | 5–10% | draft, verify logits, topk/top1, accept scan |
| Communication workers | residual | TP all-reduce, EP dispatch/combine, metadata |

This is not a static final partition. It is a profiling baseline. After route skew is measured, persistent workers should use work stealing.

## Warp specialization for MXFP4 expert GEMM

A starting CTA shape is 256 threads / 8 warps.

| Warp group | Role |
|---|---|
| warps 0–2 | global/TMA/cp.async load of activation tile and packed weight tile |
| warp 3 | E8M0 scale prefetch and nibble decode staging |
| warps 4–7 | Tensor Core MMA and accumulator update |

The initial TileLang implementation should use `T.Pipelined` and `T.gemm`. If the generated code does not expose enough control for B300/SM120 packed FP4 lowering, move the decode path to Level 3 explicit tile code or custom CUDA inline PTX/CUTLASS interop.

## Queue policy

Persistent decode engine queue entries:

```c
struct WorkItem {
  uint32_t request_id;
  uint16_t layer_id;
  uint16_t kind;       // ATTENTION, MOE_GEMM1, MOE_GEMM2, DFLASH, COMM
  uint32_t token_start;
  uint32_t token_count;
  uint32_t expert_id;
  uint64_t payload_ptr;
};
```

Scheduling policy:

1. DFlash cycle emits a block of up to 8 candidate tokens.
2. Target verify schedules layer work into persistent queue.
3. MoE workers pull expert bucket tasks and steal across hot experts.
4. Communication workers consume NCCL/TP/EP tasks as early as dependency allows.
5. Accept scan commits output tokens and schedules next draft.

## Nsight regression gate

Each optimization must report:

- p50/p95/p99 decode cycle time
- p50/p95/p99 GPU idle gap per rank
- exposed NCCL time
- kernel count per accepted token
- accepted tokens per verify cycle
- 1ms bucket busy percentage

A change that improves mean TPS but increases p99 jitter by >20% is rejected.
