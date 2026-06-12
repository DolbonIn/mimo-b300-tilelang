from __future__ import annotations

import numpy as np

from mimo_b300_tilelang.mxfp4 import (
    E2M1_VALUES,
    MXFP4Tensor,
    dequantize_mxfp4,
    fuse_uint4_to_uint8,
    quantize_mxfp4,
    unfuse_uint8_to_uint4,
)


def test_uint4_pack_order_roundtrip() -> None:
    x = np.arange(16, dtype=np.uint8).reshape(2, 8) & 0x0F
    packed = fuse_uint4_to_uint8(x)
    assert int(packed[0, 0]) == (1 << 4) | 0
    assert int(packed[0, 1]) == (3 << 4) | 2
    restored = unfuse_uint8_to_uint4(packed)
    np.testing.assert_array_equal(restored, x)


def test_manual_dequant_block() -> None:
    uint4 = np.array([[0, 1, 2, 3, 4, 5, 6, 7] * 4], dtype=np.uint8)
    packed = fuse_uint4_to_uint8(uint4)
    t = MXFP4Tensor(packed=packed, scale_u8=np.array([127], dtype=np.uint8), original_shape=(1, 32))
    out = dequantize_mxfp4(t)
    expected = np.tile(E2M1_VALUES, 4).reshape(1, 32)
    np.testing.assert_allclose(out, expected, atol=0, rtol=0)


def test_quantize_dequantize_shape_and_scale() -> None:
    x = np.linspace(-6, 6, 64, dtype=np.float32).reshape(2, 32)
    t = quantize_mxfp4(x, block_size=32)
    assert t.packed.shape == (2, 16)
    assert t.scale_u8.shape == (2,)
    out = dequantize_mxfp4(t)
    assert out.shape == x.shape
    assert np.max(np.abs(out - x)) < 2.0


def test_all_zero_block_is_stable() -> None:
    x = np.zeros((2, 32), dtype=np.float32)
    t = quantize_mxfp4(x)
    out = dequantize_mxfp4(t)
    assert np.all(np.isfinite(out))
    np.testing.assert_allclose(out, x, atol=0, rtol=0)
