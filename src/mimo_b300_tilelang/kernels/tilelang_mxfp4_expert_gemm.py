from __future__ import annotations

from pathlib import Path

TILELANG_MXFP4_EXPERT_GEMM_CODE = r'''
# Experimental TileLang template for MiMo W4A16 MXFP4 expert GEMM.
# This follows the documented TileLang T.Kernel/T.alloc_shared/T.alloc_fragment/
# T.Pipelined/T.copy/T.gemm pattern and marks the MXFP4 decode point that must
# be lowered for B300/SM120.
import tilelang
import tilelang.language as T


@tilelang.jit(out_idx=[-1])
def mxfp4_expert_gemm(
    M: int,
    K: int,
    N: int,
    E: int,
    block_M: int = 8,
    block_N: int = 128,
    block_K: int = 128,
    num_stages: int = 4,
    threads: int = 256,
):
    @T.prim_func
    def kernel(
        X: T.Tensor((M, K), "bfloat16"),
        # Reference SGLang/FlashInfer shapes are usually [E, 2*N, K/2]
        # for w13 and [E, K, N/2] for w2. This template uses an abstract
        # [E, N, K/2] orientation; loader/interleave code must adapt.
        W_packed: T.Tensor((E, N, K // 2), "uint8"),
        S_e8m0: T.Tensor((E, N, K // 32), "uint8"),
        expert_id: T.Tensor((M,), "int32"),
        Y: T.Tensor((M, N), "bfloat16"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M), threads=threads) as (bn, bm):
            Xs = T.alloc_shared((block_M, block_K), "bfloat16")
            Wq = T.alloc_shared((block_N, block_K // 2), "uint8")
            Ss = T.alloc_shared((block_N, block_K // 32), "uint8")
            # B300 path should lower decode to a tensor-core compatible fragment.
            # fp8_e4m3 is a placeholder carrier in this template.
            Wd = T.alloc_shared((block_K, block_N), "float8_e4m3")
            Acc = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(Acc)

            e = expert_id[bm * block_M]
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=num_stages):
                T.copy(X[bm * block_M, ko * block_K], Xs)
                T.copy(W_packed[e, bn * block_N, ko * (block_K // 2)], Wq)
                T.copy(S_e8m0[e, bn * block_N, ko * (block_K // 32)], Ss)

                # TODO(B300): decode MXFP4 low/high nibbles to E2M1 values,
                # apply exp2(scale_u8 - 127), and place the dequantized tile in
                # a layout accepted by T.gemm / TCGEN5. Validate this against
                # src/mimo_b300_tilelang/mxfp4.py and SGLang MXFP4QuantizeUtil.
                # decode_mxfp4_tile(Wq, Ss, Wd)

                T.gemm(Xs, Wd, Acc)

            T.copy(Acc, Y[bm * block_M, bn * block_N])

    return kernel
'''


def write_kernel_template(path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(TILELANG_MXFP4_EXPERT_GEMM_CODE, encoding="utf-8")
    return p
