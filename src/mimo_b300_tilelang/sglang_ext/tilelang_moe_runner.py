from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

try:  # pragma: no cover - SGLang is optional for local unit tests.
    import torch
    from sglang.srt.layers.moe.moe_runner.base import MoeQuantInfo, MoeRunnerConfig, register_fused_func
    from sglang.srt.layers.moe.topk import TopKOutputChecker
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    SGLANG_AVAILABLE = True
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    MoeQuantInfo = object  # type: ignore
    MoeRunnerConfig = object  # type: ignore
    TopKOutputChecker = None  # type: ignore
    StandardCombineInput = object  # type: ignore
    SGLANG_AVAILABLE = False


@dataclass
class TileLangMxfp4MoeQuantInfo(MoeQuantInfo):  # type: ignore[misc]
    """Quant payload matching SGLang's FlashInfer MXFP4 fused path."""

    w13_weight: object
    w2_weight: object
    w13_weight_scale: object
    w2_weight_scale: object
    w13_bias: Optional[object] = None
    w2_bias: Optional[object] = None
    swiglu_alpha: Optional[object] = None
    swiglu_beta: Optional[object] = None
    swiglu_limit: Optional[object] = None
    moe_tp_size: int = 1
    moe_tp_rank: int = 0
    moe_ep_size: int = 1
    moe_ep_rank: int = 0
    padded_hidden: Optional[int] = None


def tilelang_mxfp4_fused_moe(*args, **kwargs):
    """Entry point for the compiled TileLang fused MoE kernel."""

    raise NotImplementedError(
        "TileLang MXFP4 fused MoE kernel is not compiled yet. Run M1_TILELANG_MOE_GEMM_SWEEP first."
    )


if SGLANG_AVAILABLE:  # pragma: no cover

    @register_fused_func("none", "tilelang_mxfp4")
    def fused_experts_none_to_tilelang_mxfp4(dispatch_output, quant_info, runner_config: MoeRunnerConfig):
        if not isinstance(quant_info, TileLangMxfp4MoeQuantInfo):
            raise TypeError(f"Unexpected quant_info type: {type(quant_info)}")

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()

        origin_hidden = x.shape[-1]
        padded_hidden = quant_info.padded_hidden
        do_pad = padded_hidden is not None and padded_hidden != origin_hidden
        if do_pad:
            x = torch.nn.functional.pad(x, (0, padded_hidden - origin_hidden), mode="constant", value=0.0)

        out = tilelang_mxfp4_fused_moe(
            input=x,
            topk_ids=topk_output.topk_ids.to(torch.int),
            topk_weights=topk_output.topk_weights,
            w13_weight=quant_info.w13_weight,
            w2_weight=quant_info.w2_weight,
            w13_weight_scale=quant_info.w13_weight_scale,
            w2_weight_scale=quant_info.w2_weight_scale,
            w13_bias=quant_info.w13_bias,
            w2_bias=quant_info.w2_bias,
            swiglu_alpha=quant_info.swiglu_alpha,
            swiglu_beta=quant_info.swiglu_beta,
            swiglu_limit=quant_info.swiglu_limit,
            tp_size=quant_info.moe_tp_size,
            tp_rank=quant_info.moe_tp_rank,
            ep_size=quant_info.moe_ep_size,
            ep_rank=quant_info.moe_ep_rank,
            config=runner_config,
        )
        if do_pad:
            out = out[:, :origin_hidden].contiguous()
        return StandardCombineInput(hidden_states=out)
