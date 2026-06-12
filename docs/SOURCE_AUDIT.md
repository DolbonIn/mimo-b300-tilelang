# Source audit: 실제 코드/문서에서 확인한 구현 지점

이 문서는 repo를 만들 때 확인한 공개 코드/문서의 구현 지점을 정리한다. 실험 계획은 이 감사 결과를 기준으로 만들어졌다.

## 1. TileRT / Xiaomi MiMo UltraSpeed 문서에서 도출한 시스템 요구사항

- TileRT 문서는 1000+ TPS 영역에서 병목이 단일 커널 FLOPs가 아니라 operator boundary, host launch, hardware sync, global-memory round trip이 만든 execution gap이라고 설명한다.
- TileRT 해법은 operator-by-operator launch가 아니라 persistent engine, continuous prefetch, tile-level pipelining, warp specialization, heterogeneous workers이다.
- Xiaomi 문서는 MiMo-V2.5-Pro-UltraSpeed에서 MoE experts만 FP4/MXFP4로 낮추고 DFlash block-level masked parallel prediction을 사용한다고 설명한다.
- DFlash block size는 8이고, acceptance-length 목표는 coding 6.30, math/reasoning 5.56, agent 4.29 수준이다.

## 2. Hugging Face MiMo-V2.5-Pro-FP4-DFlash config에서 확정한 shape

- backbone: 1.02T total / 42B active
- hidden_size: 6144
- layers: 70
- attention_heads: 128
- kv_heads: 8
- qk_head_dim: 192
- v_head_dim: 128
- MoE experts: 384
- top_k: 8
- mxfp4_block_size: 32
- SWA window: 128
- DFlash block size: 8
- DFlash capture layers: [0, 15, 31, 47, 69]

## 3. SGLang MXFP4 reference semantics

File: `python/sglang/srt/layers/quantization/mxfp4_tensor.py`

Key facts:

- `E2M1_values = [0, 0.5, 1, 1.5, 2, 3, 4, 6]`
- `E2M1_bounds = [0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5]`
- Two fp4 values are fused into one uint8. Even index goes to low nibble, odd index goes to high nibble.
- Scale is E8M0 stored as uint8 with bias 127. Dequant scale factor is `exp2(scale_u8 - 127)`.

Repo implementation:

- `src/mimo_b300_tilelang/mxfp4.py` mirrors this behavior and has tests in `tests/test_mxfp4.py`.

## 4. SGLang MoE runner extension points

Files:

- `python/sglang/srt/layers/moe/moe_runner/base.py`
- `python/sglang/srt/layers/moe/moe_runner/runner.py`
- `python/sglang/srt/layers/moe/moe_runner/flashinfer_mxfp4.py`

Key facts:

- `MoeRunnerConfig` stores MoE shape/routing metadata.
- `MoeQuantInfo` is the payload carrier for quantized weights and scales.
- `FusedOpPool.register_fused_func(a2a_backend, runner_backend, func)` registers fused paths.
- `MoeRunner.run()` first checks whether a fused func exists; if yes, it calls that directly. Otherwise it runs pre-permute → runner_core → post-permute.
- `flashinfer_mxfp4.py` registers `@register_fused_func("none", "flashinfer_mxfp4")` and drives FlashInfer `cutlass_fused_moe(use_w4_group_scaling=True)`.
- The FlashInfer quant info uses:
  - `w13_weight: [E, 2*N, K/2]` packed uint8
  - `w2_weight: [E, K, N/2]` packed uint8
  - `w13_weight_scale: [E, 2*N, K/32]` uint8 viewed as int32
  - `w2_weight_scale: [E, K, N/32]` uint8 viewed as int32

Repo implementation:

- `src/mimo_b300_tilelang/sglang_ext/tilelang_moe_runner.py` mirrors this structure with a `tilelang_mxfp4` skeleton.
- Actual SGLang integration requires adding `tilelang_mxfp4` to SGLang `MoeRunnerBackend` enum or mapping it through an experimental monkey-patch.

## 5. SGLang DFlash risk source

The public SGLang issue around MiMo FP4 DFlash reports that after multiple compatibility fixes, 8×B300 TP8/EP8 still showed low accept length around 1.42 while the advertised value was much higher. This makes DFlash semantic reproduction a hard gate before kernel optimization.

Repo implementation:

- `M0_ACCEPT_SGLANG_BASELINE` and `M0_DFLASH_ARTIFACT_VARIANTS` are deliberately placed before any TileLang GEMM benchmark.
- `scripts/parse_sglang_log.py` extracts acceptance and TPS-like signals from server/client logs.

## 6. TileLang implementation pattern

TileLang matmul examples use:

- `@tilelang.jit`
- `T.Kernel`
- `T.alloc_shared`
- `T.alloc_fragment`
- `T.Pipelined`
- `T.copy`
- `T.gemm`

Repo implementation:

- `src/mimo_b300_tilelang/kernels/tilelang_mxfp4_expert_gemm.py` provides a concrete kernel template with a clearly marked `decode_mxfp4_tile` lowering point.
- The first implementation path is not “write one giant persistent engine,” but:
  1. reference MXFP4 dequant correctness
  2. standalone TileLang expert GEMM
  3. fused MoE runner wrapper
  4. CUDA Graph/persistent scheduling
