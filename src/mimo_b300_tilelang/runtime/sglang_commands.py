from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SGLangLaunchConfig:
    model_path: str
    tp: int = 4
    ep: int = 4
    attention_backend: str = "fa4"
    moe_runner_backend: str = "flashinfer_mxfp4"
    host: str = "0.0.0.0"
    port: int = 30000
    mem_fraction_static: float | None = None
    dflash: bool = True
    draft_tokens: int = 8
    trust_remote_code: bool = True


def build_sglang_launch_command(cfg: SGLangLaunchConfig) -> list[str]:
    cmd = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        cfg.model_path,
        "--host",
        cfg.host,
        "--port",
        str(cfg.port),
        "--attention-backend",
        cfg.attention_backend,
        "--moe-runner-backend",
        cfg.moe_runner_backend,
        "--tp",
        str(cfg.tp),
        "--ep",
        str(cfg.ep),
    ]
    if cfg.trust_remote_code:
        cmd.append("--trust-remote-code")
    if cfg.mem_fraction_static is not None:
        cmd += ["--mem-fraction-static", str(cfg.mem_fraction_static)]
    if cfg.dflash:
        cmd += [
            "--speculative-algorithm",
            "DFLASH",
            "--speculative-num-draft-tokens",
            str(cfg.draft_tokens),
        ]
    return cmd
