from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class MimoV25ProFP4DFlashConfig:
    """Shape constants used by the MiMo-V2.5-Pro-FP4-DFlash experiments."""

    model_name: str = "XiaomiMiMo/MiMo-V2.5-Pro-FP4-DFlash"
    hidden_size: int = 6144
    num_layers: int = 70
    num_attention_heads: int = 128
    num_key_value_heads: int = 8
    qk_head_dim: int = 192
    v_head_dim: int = 128
    num_experts: int = 384
    top_k: int = 8
    mxfp4_block_size: int = 32
    swa_window: int = 128
    dflash_block_size: int = 8
    dflash_capture_layers: Tuple[int, ...] = field(default=(0, 15, 31, 47, 69))
    max_context: int = 1_048_576

    @property
    def experts_per_gpu_tp4_ep4(self) -> int:
        return self.num_experts // 4

    def validate(self) -> None:
        if self.hidden_size % self.mxfp4_block_size != 0:
            raise ValueError("hidden_size must be divisible by MXFP4 block size")
        if self.num_experts % 4 != 0:
            raise ValueError("num_experts must be divisible by 4 for TP4/EP4 baseline")
        if self.top_k > self.num_experts:
            raise ValueError("top_k cannot exceed num_experts")
