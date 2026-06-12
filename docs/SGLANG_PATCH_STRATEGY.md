# SGLang patch strategy for TileLang MXFP4 MoE

The goal is to integrate TileLang kernels with the same shape and semantic contract used by SGLang's `flashinfer_mxfp4` fused path.

## Existing SGLang path

`flashinfer_mxfp4.py` registers a fused function:

```python
@register_fused_func("none", "flashinfer_mxfp4")
def fused_experts_none_to_flashinfer_mxfp4(dispatch_output, quant_info, runner_config):
    ...
```

It receives:

- `dispatch_output.hidden_states`
- `dispatch_output.topk_output`
- `quant_info.w13_weight`, `quant_info.w2_weight`
- `quant_info.w13_weight_scale`, `quant_info.w2_weight_scale`
- TP/EP topology

Then it calls FlashInfer `cutlass_fused_moe(..., use_w4_group_scaling=True, activation_type=Swiglu)`.

## Proposed TileLang path

Add a new backend enum in SGLang:

```python
class MoeRunnerBackend(Enum):
    ...
    TILELANG_MXFP4 = "tilelang_mxfp4"
```

Update `MoeRunner.__init__`:

```python
elif runner_backend.is_tilelang_mxfp4():
    self.runner_core = None  # fused path only initially
```

Register a fused function:

```python
@register_fused_func("none", "tilelang_mxfp4")
def fused_experts_none_to_tilelang_mxfp4(dispatch_output, quant_info, runner_config):
    topk_output = dispatch_output.topk_output
    if TopKOutputChecker.format_is_bypassed(topk_output):
        topk_output = topk_output.to_standard()
    return tilelang_mxfp4_fused_moe(...)
```

This repo contains the skeleton in:

```text
src/mimo_b300_tilelang/sglang_ext/tilelang_moe_runner.py
```

## Integration stages

### Stage 0: out-of-tree validation

- Do not patch SGLang yet.
- Run `M1_MXFP4_DEQUANT_BITEXACT` and standalone TileLang GEMM microbench.

### Stage 1: experimental backend flag

- Add `tilelang_mxfp4` enum.
- Keep FlashInfer as fallback.
- Add env flag:

```bash
MIMO_TILELANG_MOE_FALLBACK=flashinfer
```

If TileLang kernel throws or correctness check fails, fallback and mark ledger run as failed.

### Stage 2: layer-level shadow mode

- Run both FlashInfer and TileLang for selected layers.
- Compare max abs diff and cosine.
- Discard TileLang output until diff passes.

### Stage 3: active mode

- Use TileLang output.
- Record per-layer NVTX ranges.
- Compare greedy output exactness.

### Stage 4: persistent mode

- Move from fused op launch to persistent queue.
- Keep SGLang request admission / tokenizer / API server.
- Device-side queue owns steady-state decode.

## DFlash-specific blockers

Do not start active TileLang MoE mode unless:

- DFlash hidden capture matches reference.
- `mask_embedding.pt` source is locked.
- compact-window `cache_loc` policy is locked.
- accept length is recovered or explicitly accepted as a known artifact mismatch.

## Patch checklist

- [ ] Add backend enum: `tilelang_mxfp4`
- [ ] Add server arg validation for backend
- [ ] Register fused function for `("none", "tilelang_mxfp4")`
- [ ] Reuse FlashInfer quant info shapes or introduce compatible `TileLangMxfp4MoeQuantInfo`
- [ ] Add shadow compare mode
- [ ] Add NVTX ranges around TileLang kernels
- [ ] Add fallback on correctness failure
- [ ] Add CI microtests for MXFP4 dequant and shape checks
