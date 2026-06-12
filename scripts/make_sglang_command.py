#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))


import argparse
import shlex

from mimo_b300_tilelang.runtime.sglang_commands import SGLangLaunchConfig, build_sglang_launch_command


def main() -> None:
    parser = argparse.ArgumentParser(description="Print an SGLang launch command for MiMo FP4 DFlash experiments")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp", type=int, default=4)
    parser.add_argument("--ep", type=int, default=4)
    parser.add_argument("--attention-backend", default="fa4")
    parser.add_argument("--moe-runner-backend", default="flashinfer_mxfp4")
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--mem-fraction-static", type=float, default=None)
    parser.add_argument("--dflash", action="store_true")
    parser.add_argument("--draft-tokens", type=int, default=8)
    args = parser.parse_args()
    cfg = SGLangLaunchConfig(
        model_path=args.model_path,
        tp=args.tp,
        ep=args.ep,
        attention_backend=args.attention_backend,
        moe_runner_backend=args.moe_runner_backend,
        port=args.port,
        mem_fraction_static=args.mem_fraction_static,
        dflash=args.dflash,
        draft_tokens=args.draft_tokens,
    )
    print(shlex.join(build_sglang_launch_command(cfg)))


if __name__ == "__main__":
    main()
