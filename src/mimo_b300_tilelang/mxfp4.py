from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

E2M1_MAX = 6.0
E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E2M1_BOUNDS = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)


@dataclass(frozen=True)
class MXFP4Tensor:
    """Packed MXFP4 tensor with E8M0 block scales.

    The packing intentionally mirrors SGLang's `MXFP4QuantizeUtil`:
    even fp4 element -> low nibble, odd fp4 element -> high nibble.
    """

    packed: np.ndarray
    scale_u8: np.ndarray
    original_shape: tuple[int, ...]
    block_size: int = 32


def _as_float32_array(x: np.ndarray | Sequence[float]) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    if arr.size == 0:
        raise ValueError("MXFP4 quantization requires a non-empty tensor")
    return arr


def fuse_uint4_to_uint8(x_uint4: np.ndarray) -> np.ndarray:
    """Fuse low/high uint4 values into uint8."""

    x = np.asarray(x_uint4, dtype=np.uint8)
    if x.shape[-1] % 2 != 0:
        pad_shape = list(x.shape)
        pad_shape[-1] = 1
        x = np.concatenate([x, np.zeros(pad_shape, dtype=np.uint8)], axis=-1)
    left = x[..., 0::2] & 0x0F
    right = x[..., 1::2] & 0x0F
    return ((right << 4) | left).astype(np.uint8)


def unfuse_uint8_to_uint4(x_uint8: np.ndarray) -> np.ndarray:
    x = np.asarray(x_uint8, dtype=np.uint8)
    shape = list(x.shape)
    shape[-1] *= 2
    out = np.zeros(shape, dtype=np.uint8)
    out[..., 0::2] = x & 0x0F
    out[..., 1::2] = (x >> 4) & 0x0F
    return out


def _cast_fp4_e2m1(x_scaled: np.ndarray) -> np.ndarray:
    sign = np.sign(x_scaled)
    sign_bit = ((2 - sign) // 2).astype(np.uint8)
    ord_ = np.sum((np.abs(x_scaled)[..., None] - E2M1_BOUNDS) > 0, axis=-1).astype(np.uint8)
    return ((sign_bit << 3) | ord_).astype(np.uint8)


def quantize_mxfp4(x: np.ndarray | Sequence[float], block_size: int = 32) -> MXFP4Tensor:
    arr = _as_float32_array(x)
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if arr.size % block_size != 0:
        raise ValueError(f"tensor with {arr.size} values is not divisible by block_size={block_size}")

    original_shape = tuple(arr.shape)
    blocks = arr.reshape(-1, block_size)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        descale = amax / E2M1_MAX
        log2_descale = np.log2(descale)
    e8m0_unbiased = np.ceil(np.maximum(log2_descale, -127.0))
    e8m0_unbiased = np.where(np.isfinite(e8m0_unbiased), e8m0_unbiased, -127.0)
    scaled = (blocks / np.exp2(e8m0_unbiased)).reshape(original_shape)
    fp4 = _cast_fp4_e2m1(scaled)
    packed = fuse_uint4_to_uint8(fp4)
    scale_u8 = (e8m0_unbiased.reshape(-1) + 127).astype(np.uint8)
    return MXFP4Tensor(packed=packed, scale_u8=scale_u8, original_shape=original_shape, block_size=block_size)


def dequantize_mxfp4(t: MXFP4Tensor, dtype: np.dtype = np.float32) -> np.ndarray:
    if t.block_size <= 0:
        raise ValueError("block_size must be positive")
    uint4 = unfuse_uint8_to_uint4(t.packed)
    needed = int(np.prod(t.original_shape))
    uint4 = uint4.reshape(-1)[:needed].reshape(t.original_shape)
    sign = 1.0 - 2.0 * (((uint4 & 0b1000) >> 3).astype(np.float32))
    magnitude = (uint4 & 0b0111).astype(np.int64)
    values = E2M1_VALUES[magnitude]
    x_float = sign * values
    blocks = x_float.reshape(-1, t.block_size)
    scale_factor = np.exp2(t.scale_u8.astype(np.float32) - 127.0).reshape(-1, 1)
    out = (blocks * scale_factor).reshape(t.original_shape)
    return out.astype(dtype)


def max_abs_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(np.asarray(a, dtype=np.float32) - np.asarray(b, dtype=np.float32))))


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    av = np.asarray(a, dtype=np.float32).reshape(-1)
    bv = np.asarray(b, dtype=np.float32).reshape(-1)
    denom = float(np.linalg.norm(av) * np.linalg.norm(bv))
    if denom == 0.0:
        return 1.0 if np.allclose(av, bv) else 0.0
    return float(np.dot(av, bv) / denom)
